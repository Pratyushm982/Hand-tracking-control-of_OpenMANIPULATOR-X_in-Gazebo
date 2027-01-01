"""Guided calibration in the tracker window (Phase 7): under 60 s, writes data/calibration/<user>.json.

For each pose in teleop_core.calibration.POSES the window shows an instruction, waits
`ready_s` once the frames are valid ("get ready"), then records `capture_s` of valid frames
and keeps the median reach / pitch / pinch. An invalid frame during capture restarts that pose.
teleop_core.calibration.derive turns the captures into mapping + gripper settings. While
calibrating, the tracker sends every HandFrame with "hold", so the robot does not move.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from teleop_core import calibration as C

PROMPTS = {
    "neutral": "Relaxed: elbow bent, hand in front of you, palm down (robot centre)",
    "far": "Reach FORWARD towards the camera, comfortably far",
    "left": "Move your hand to YOUR LEFT, comfortably far",
    "right": "Move your hand to YOUR RIGHT, comfortably far",
    "low": "Hand DOWN, as low as you would go to pick from the table",
    "open": "Hand flat, fingers SPREAD wide open",
    "pinch": "PINCH: thumb tip firmly on index tip",
}


def _med(values) -> float:
    """Median of the finite values (0 if the hand was never seen during an arm pose)."""
    v = [x for x in values if np.isfinite(x)]
    return round(float(np.median(v)), 4) if v else 0.0


class CalibrationFlow:
    def __init__(self, user: str, out_dir: Path, ready_s: float = 2.0, capture_s: float = 1.2,
                 max_gap_s: float = 0.5):
        self.user = user
        self.out_dir = Path(out_dir)
        self.ready_s, self.capture_s = ready_s, capture_s
        self.i = 0
        self.captures: dict[str, dict] = {}
        self.max_gap_s = max_gap_s
        self._t_ok: float | None = None
        self._t_bad: float | None = None
        self._buf: list[tuple[np.ndarray, float, float]] = []
        self.t_start = time.monotonic()
        self.done = False
        self.error = ""
        self.path: Path | None = None

    @property
    def pose(self) -> str:
        return C.POSES[min(self.i, len(C.POSES) - 1)]

    def update(self, f) -> None:
        """Feed one frame's Features."""
        if self.done:
            return
        now = time.monotonic()
        # arm poses only need the arm; open/pinch need the hand. Short dropouts are ignored (they
        # used to restart the pose, which made calibration take 112 s).
        ok = f.hand_ok and f.pos_valid if self.pose in ("open", "pinch") else f.pos_valid
        if not ok:
            if self._t_bad is None:
                self._t_bad = now
            elif now - self._t_bad > self.max_gap_s:
                self._t_ok, self._buf = None, []
            return
        self._t_bad = None
        if self._t_ok is None:
            self._t_ok = now
        if now - self._t_ok < self.ready_s:
            return
        self._buf.append((np.asarray(f.reach, float), float(f.pitch) if f.hand_ok else np.nan,
                          float(f.pinch) if f.hand_ok else np.nan))
        if now - self._t_ok >= self.ready_s + self.capture_s:
            R = np.array([b[0] for b in self._buf])
            self.captures[self.pose] = {"reach": np.median(R, axis=0).round(4).tolist(),
                                        "pitch": _med([b[1] for b in self._buf]),
                                        "pinch": _med([b[2] for b in self._buf]),
                                        "frames": len(self._buf)}
            self.i += 1
            self._t_ok, self._buf = None, []
            if self.i >= len(C.POSES):
                self._finish()

    def _finish(self) -> None:
        self.done = True
        try:
            derived = C.derive(self.captures)
        except C.CalibrationError as e:
            self.error = str(e)
            return
        derived["duration_s"] = round(time.monotonic() - self.t_start, 1)
        self.path = C.save(self.out_dir / f"{self.user}.json", self.user, self.captures, derived)

    def text(self) -> tuple[str, str, float]:
        """(headline, instruction, progress 0..1 of the current pose) for the overlay."""
        if self.done:
            if self.error:
                return "CALIBRATION FAILED", self.error + "  (q to quit, run again)", 1.0
            return "CALIBRATION SAVED", f"{self.path}  (q to quit)", 1.0
        head = f"CALIBRATION {self.i + 1}/{len(C.POSES)}: {self.pose.upper()}"
        if self._t_ok is None:
            return head, PROMPTS[self.pose] + "  (waiting for your arm / hand)", 0.0
        el = time.monotonic() - self._t_ok
        if el < self.ready_s:
            return head, PROMPTS[self.pose] + f"  get ready {self.ready_s - el:.1f} s", el / (self.ready_s + self.capture_s)
        return head, PROMPTS[self.pose] + "  HOLD STILL", el / (self.ready_s + self.capture_s)
