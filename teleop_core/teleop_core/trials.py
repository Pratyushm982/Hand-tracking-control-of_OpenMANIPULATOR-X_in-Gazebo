"""A set of timed tries (Phase 8): red cube into the bowl, practice tries first, then the ones that
count. It runs itself after one key press: reset, wait until everything is ready, time, short rest, next.

The clock starts when the cubes are back, the robot is free and it is following the hand. It stops
when the red cube has been let go and lies in the bowl (confirmed for 1 s; that second is not counted).
A try that is given up (r pressed while the clock runs) or takes longer than `timeout_s` is a miss:
every started try is recorded, nothing is quietly dropped. Pure Python.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Step(str, Enum):
    WAIT = "WAIT"        # for the first key press
    SETTLE = "SETTLE"    # cubes going back, robot getting free
    RUN = "RUN"
    REST = "REST"
    DONE = "DONE"


@dataclass
class Trials:
    count: int = 10
    practice: int = 2
    timeout_s: float = 180.0
    rest_s: float = 3.0
    slip_s: float = 2.0                    # r right after the clock started is a slip: ignored
    step_: Step = Step.WAIT
    index: int = 0                         # 0-based, practice tries first
    results: list = field(default_factory=list)
    seconds: float = 0.0
    _t: float = 0.0
    _asked: float = -1e9
    _in: float | None = None

    @property
    def counted(self) -> bool:
        return self.index >= self.practice

    @property
    def label(self) -> str:
        if self.step_ == Step.WAIT:
            return ""
        if self.step_ == Step.DONE:
            return f"DONE {self.good}/{self.count}"
        return (f"TRY {self.index - self.practice + 1}/{self.count}" if self.counted
                else f"PRACTICE {self.index + 1}/{self.practice}")

    @property
    def good(self) -> int:
        return sum(r["success"] for r in self.results if r["counted"])

    def press(self, now: float) -> dict | None:
        """The r key. Returns the record of a try that was given up, if one was running."""
        rec = None
        if self.step_ == Step.RUN and now - self._t > self.slip_s:
            rec = self._finish(now, False, "given up", now - self._t)
        elif self.step_ == Step.WAIT:
            self._settle(now)
        elif self.step_ == Step.REST:
            self._t = now - self.rest_s        # skip the rest of the pause; step() moves on
        return rec

    def _settle(self, now: float) -> None:
        self.step_, self._t, self._asked, self._in, self.seconds = Step.SETTLE, now, -1e9, None, 0.0

    def _finish(self, now: float, success: bool, why: str, seconds: float) -> dict:
        rec = {"n": self.index - self.practice + 1 if self.counted else self.index + 1,
               "counted": self.counted, "success": success, "seconds": round(seconds, 2), "why": why}
        self.results.append(rec)
        self.seconds = seconds
        self.step_, self._t = Step.REST, now
        return rec

    def step(self, now: float, *, home: bool, free: bool, following: bool, in_bowl: bool) -> tuple[bool, dict | None]:
        """One control tick -> (put the cubes back now?, record of a try that just ended)."""
        if self.step_ == Step.SETTLE:
            if not free:
                return False, None
            if now - self._asked > 4.0:            # also asks again if a cube did not go back
                self._asked = now
                return True, None
            if now - self._asked > 1.0 and home and following:
                self.step_, self._t, self._in = Step.RUN, now, None
        elif self.step_ == Step.RUN:
            self.seconds = now - self._t
            self._in = (self._in if self._in is not None else now) if in_bowl else None
            if self._in is not None and now - self._in >= 1.0:
                return False, self._finish(now, True, "in the bowl", self._in - self._t)
            if self.seconds > self.timeout_s:
                return False, self._finish(now, False, "time limit", self.timeout_s)
        elif self.step_ == Step.REST and now - self._t >= self.rest_s and free:
            if self.index + 1 >= self.practice + self.count:
                self.step_ = Step.DONE
            else:
                self.index += 1
                self._settle(now)
        return False, None

    def hint(self) -> str | None:
        """Replaces the robot's own hint outside a running try."""
        if self.step_ == Step.WAIT:
            return f"press R to start: {self.practice} practice, then {self.count} that count"
        if self.step_ == Step.SETTLE:
            return f"{self.label}: get ready, show your OPEN hand"
        if self.step_ == Step.REST and self.results:
            r = self.results[-1]
            return f"{self.label}: " + (f"{r['seconds']:.1f} s, well done" if r["success"] else f"missed ({r['why']})")
        if self.step_ == Step.DONE:
            return f"ALL DONE: {self.good} of {self.count}. Press Q"
        return None
