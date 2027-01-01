"""Table control + assisted grab (D41): the default control scheme from Phase 7.

Your arm moves the gripper over the table in two axes only, the two a webcam measures well:

    hand left / right (person y)   -> gripper left / right      (robot y)
    hand up / down    (person z)   -> gripper further out / in  (robot x; "up" on the top-down map)

Height and pitch are automatic: the gripper hovers at `hover_z`, pointing straight down. A firm
pinch starts the grab: the arm lowers to `grasp_z`, closes, and lifts back to hover height, all
by itself (the Phase 4 scripted grasp). While carrying, the gripper follows your hand again;
opening your fingers drops the cube.

    HOVER --pinch--> LOWER --at grasp_z--> CLOSE --close_wait--> LIFT --at hover--> CARRY
      ^                | open hand: abort (LIFT, gripper open)                        |
      +------ DROP <---+--------------------------- open hand ------------------------+

`grab` input per step: True = firm pinch, False = open hand, None = hand not seen (no change).
Pure Python; the teleop node calls `step` every control tick while TRACKING.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from .config import AssistConfig, MappingConfig


class Phase(str, Enum):
    HOVER = "HOVER"
    LOWER = "LOWER"
    CLOSE = "CLOSE"
    LIFT = "LIFT"
    CARRY = "CARRY"
    DROP = "DROP"


# Short hint for the tracker window, per phase.
HINT = {
    Phase.HOVER: "move over a cube, PINCH to grab",
    Phase.LOWER: "lowering... (open hand to cancel)",
    Phase.CLOSE: "grabbing...",
    Phase.LIFT: "lifting...",
    Phase.CARRY: "move over the bowl, OPEN hand to drop",
    Phase.DROP: "dropping...",
}


class PlanarMapper:
    """reach (person frame) -> robot (x, y) on the table, linear per axis, clamped to the range."""

    def __init__(self, cfg: MappingConfig):
        self.cfg = cfg

    @staticmethod
    def _lin(v: float, src, dst) -> float:
        u = (v - src[0]) / (src[1] - src[0])
        u = min(max(u, 0.0), 1.0)
        return float(dst[0] + u * (dst[1] - dst[0]))

    def __call__(self, reach) -> np.ndarray:
        r = np.asarray(reach, dtype=float)
        if r.shape != (3,) or not np.all(np.isfinite(r)):
            raise ValueError(f"reach must be 3 finite numbers, got {reach!r}")
        c = self.cfg
        x = self._lin(r[2], c.planar_person_z, c.planar_robot_x)
        y = self._lin(r[1], c.planar_person_y, c.planar_robot_y)
        return np.array([x, y])

    def inverse(self, xy) -> np.ndarray:
        """Robot (x, y) -> a person reach that maps onto it (for the fake tracker's scripts)."""
        c = self.cfg
        z = self._lin(xy[0], c.planar_robot_x, c.planar_person_z)
        y = self._lin(xy[1], c.planar_robot_y, c.planar_person_y)
        return np.array([0.5, y, z])


@dataclass
class AssistOut:
    xyz: np.ndarray       # tool target, arm base frame (m)
    gripper: float        # gripper_left_joint target (m)
    phase: Phase
    xy_locked: bool       # True while the hand does not move the gripper (LOWER/CLOSE/LIFT)


class GrabAssist:
    def __init__(self, cfg: AssistConfig, pos_open: float, pos_closed: float, xy0=(0.13, 0.0)):
        self.cfg = cfg
        self.pos_open, self.pos_closed = float(pos_open), float(pos_closed)
        self.phase = Phase.HOVER
        self.xy = np.asarray(xy0, dtype=float)
        self.z = float(cfg.hover_z)
        self.closed = False
        self._t = 0.0           # time in the current phase (s)
        self._abort = False     # LIFT after an aborted LOWER (gripper stays open)

    def reset(self, carrying: bool, xy) -> None:
        """Switched on mid-session: keep holding the cube if the gripper is already closed."""
        self.closed, self._abort = bool(carrying), False
        self.xy = np.asarray(xy, dtype=float)
        self.z = float(self.cfg.hover_z)
        self._go(Phase.CARRY if carrying else Phase.HOVER)

    def _go(self, phase: Phase) -> None:
        self.phase, self._t = phase, 0.0

    def _ramp(self, target: float, dt: float) -> bool:
        step = self.cfg.z_speed * dt
        self.z = target if abs(target - self.z) <= step else self.z + step * np.sign(target - self.z)
        return self.z == target

    def step(self, dt: float, xy, grab: bool | None) -> AssistOut:
        c = self.cfg
        self._t += dt
        p = self.phase
        follow = p in (Phase.HOVER, Phase.CARRY, Phase.DROP)
        if follow and xy is not None:
            self.xy = np.asarray(xy, dtype=float)

        if p == Phase.HOVER:
            self.closed = False
            self._ramp(c.hover_z, dt)
            if grab is True:
                self._abort = False
                self._go(Phase.LOWER)
        elif p == Phase.LOWER:
            if grab is False:
                self._abort = True
                self._go(Phase.LIFT)
            elif self._ramp(c.grasp_z, dt):
                self._go(Phase.CLOSE)
        elif p == Phase.CLOSE:
            # let the arm settle at grasp height, then close and wait for the fingers
            if self._t >= c.settle_wait:
                self.closed = True
            if self._t >= c.settle_wait + c.close_wait:
                self._go(Phase.LIFT)
        elif p == Phase.LIFT:
            if self._ramp(c.hover_z, dt):
                self._go(Phase.HOVER if self._abort or not self.closed else Phase.CARRY)
        elif p == Phase.CARRY:
            self._ramp(c.hover_z, dt)
            if grab is False:
                self._go(Phase.DROP)
        elif p == Phase.DROP:
            self.closed = False
            if self._t >= c.release_wait:
                self._go(Phase.HOVER)

        locked = self.phase in (Phase.LOWER, Phase.CLOSE, Phase.LIFT)
        g = self.pos_closed if self.closed else self.pos_open
        return AssistOut(np.array([self.xy[0], self.xy[1], self.z]), g, self.phase, locked)
