"""Hand-follow mode (D43): hand only, still when you are still, snap-to-cube grab.

    webcam hand -> robot target (screen left/right -> left/right, screen height -> height,
                   hand size -> forward/back)
    StillLock   -> the target freezes exactly while the hand is still
    SnapGrab    -> speed-limited target; a pinch near a cube lines up, lowers, grabs and lifts

The gripper always points down, inside a region it can reach that way. Pure Python.
"""

from __future__ import annotations

import math
from enum import Enum

import numpy as np

from .config import HandConfig


class StillLock:
    """Hold the output exactly while the input only jitters; follow it once it really moves.

    Unlocked: output = input. When the input stays within `enter` of one point for `hold_s`, the
    output locks there until the input is more than `exit` away. `weights` scale each axis
    (< 1 for a noisy axis, so its jitter counts less)."""

    def __init__(self, enter: float, exit: float, hold_s: float, weights=(1.0, 1.0, 1.0)):
        self.enter, self.exit, self.hold_s = enter, exit, hold_s
        self.w = np.asarray(weights, dtype=float)
        self.reset()

    def reset(self) -> None:
        self.locked = False
        self._ref: np.ndarray | None = None
        self._t_ref = 0.0

    def __call__(self, x, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self._ref is None:
            self._ref, self._t_ref = x.copy(), t
        dist = float(np.linalg.norm((x - self._ref) * self.w))
        if self.locked:
            if dist <= self.exit:
                return self._ref.copy()
            self.locked = False
            self._ref, self._t_ref = x.copy(), t
        elif dist > self.enter:
            self._ref, self._t_ref = x.copy(), t
        elif t - self._t_ref >= self.hold_s:
            self.locked = True
            return self._ref.copy()
        return x.copy()


class Grab(str, Enum):
    FREE = "FREE"
    ALIGN = "ALIGN"
    LOWER = "LOWER"
    CLOSE = "CLOSE"
    LIFT = "LIFT"
    CARRY = "CARRY"


HINT = {
    Grab.FREE: "move over a cube, PINCH to grab",
    Grab.ALIGN: "lining up... (open hand to cancel)",
    Grab.LOWER: "lowering... (open hand to cancel)",
    Grab.CLOSE: "grabbing...",
    Grab.LIFT: "lifting...",
    Grab.CARRY: "move over the bowl, OPEN hand to drop",
}


class SnapGrab:
    """The commanded tool point: moves toward the hand target at `speed`, and grabs a nearby cube
    on a pinch. `grab` per step: True pinched, False open, None hand not seen (no change)."""

    def __init__(self, cfg: HandConfig, pos_open: float, pos_closed: float, xyz0=None):
        self.cfg = cfg
        self.pos_open, self.pos_closed = float(pos_open), float(pos_closed)
        self.p = np.array(cfg.centre if xyz0 is None else xyz0, dtype=float)
        self.reset()

    def reset(self) -> None:
        self.phase, self.closed, self._t = Grab.FREE, False, 0.0
        self._was = False           # last seen pinch state, to act on the pinch, not the holding
        self._open_s = 0.0          # how long the hand has read "open" without a break
        self._cube: np.ndarray | None = None

    def sync(self, xyz) -> None:
        """Start from where the arm really is (after a hold), so nothing jumps."""
        self.p = np.array(xyz, dtype=float)

    def _go(self, phase: Grab) -> None:
        self.phase, self._t = phase, 0.0

    def _move(self, target, dt: float, speed: float) -> bool:
        d = np.asarray(target, dtype=float) - self.p
        n = float(np.linalg.norm(d))
        step = speed * dt
        if n <= step:
            self.p = np.array(target, dtype=float)
            return True
        self.p = self.p + d * (step / n)
        return False

    def _near(self, cubes: dict):
        best = None
        for c in cubes.values():
            d = math.hypot(c[0] - self.p[0], c[1] - self.p[1])
            if c[2] < 0.04 and d <= self.cfg.snap_radius and (best is None or d < best[0]):
                best = (d, np.array(c[:2], dtype=float))
        return None if best is None else best[1]

    def step(self, dt: float, target, grab: bool | None, cubes: dict) -> tuple[np.ndarray, float, Grab]:
        c = self.cfg
        self._t += dt
        # an open hand only counts once it has lasted release_s: one flickering frame must not
        # cancel a grab or drop the cube
        if grab is True:
            self._open_s = 0.0
        elif grab is False:
            self._open_s += dt
            if self.phase != Grab.FREE and self._open_s < self.cfg.release_s:
                grab = None
        pinched_now = grab is True and not self._was
        if grab is not None:
            self._was = grab
        ph = self.phase
        if ph == Grab.FREE:
            if target is not None:
                self._move(target, dt, c.speed)
            if pinched_now:
                self._cube = self._near(cubes)
                if self._cube is not None:
                    self.closed = False
                    self._go(Grab.ALIGN)
                else:
                    self.closed = True
            elif grab is not None:
                self.closed = grab
        elif ph in (Grab.ALIGN, Grab.LOWER) and grab is False:
            self._go(Grab.LIFT)
        elif ph == Grab.ALIGN:
            if self._move((*self._cube, c.hover_z), dt, c.grab_speed):
                self._go(Grab.LOWER)
        elif ph == Grab.LOWER:
            if self._move((*self._cube, c.grasp_z), dt, c.grab_speed):
                self._go(Grab.CLOSE)
        elif ph == Grab.CLOSE:
            if self._t >= c.settle_wait:
                self.closed = True
            if self._t >= c.settle_wait + c.close_wait:
                self._go(Grab.LIFT)
        elif ph == Grab.LIFT:
            if self._move((self.p[0], self.p[1], c.hover_z), dt, c.grab_speed):
                self._go(Grab.CARRY if self.closed else Grab.FREE)
        elif ph == Grab.CARRY:
            if target is not None:
                self._move((target[0], target[1], max(target[2], c.hover_z)), dt, c.carry_speed)
            if grab is False:
                self.closed = False
                self._go(Grab.FREE)
        return self.p.copy(), self.pos_closed if self.closed else self.pos_open, self.phase
