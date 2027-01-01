"""Arm-copy mode (D44): the person's own joints drive the robot's joints. No assisted grab.

    right upper arm angle -> joint2      right elbow -> joint3      right wrist -> joint4
    left hand sideways    -> joint1 (relative: a left fist re-anchors it, like lifting a mouse)
    left fist             -> everything freezes         right pinch -> gripper

Human angles are degrees in the camera image, with the right arm held out to the side (see
tracker/hand_tracker/arm_angles.py). Each joint goes through: median -> One Euro -> Deadband
(a still arm gives an exactly still target) -> a piecewise-linear curve: fine in the middle,
where the cubes are, coarser towards the ends, so the robot still uses most of its range.
Every angle keeps its direction on screen: lift yours and the robot's lifts.

Pure Python: the same object runs in the teleop node and on recordings in the tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import kinematics as K
from .config import ArmCopyConfig, GripperConfig
from .filters import Deadband, MedianWindow, OneEuroFilter
from .gripper import PinchGripper

JOINTS = ("shoulder", "elbow", "wrist")      # -> joint2, joint3, joint4


class _Channel:
    """One measured signal: median -> One Euro -> deadband. Keeps its value while not seen."""

    def __init__(self, c: ArmCopyConfig, deadband: float, beta: float):
        self.med, self.one = MedianWindow(c.median_n), OneEuroFilter(c.mincutoff, beta, 1.0)
        self.db = Deadband(deadband)
        self.value: float | None = None

    def reset(self) -> None:
        self.med.reset()
        self.one.reset()
        self.db.reset()

    def __call__(self, x: float | None, t: float) -> float | None:
        if x is not None:
            self.value = float(self.db([self.one(float(self.med([x])[0]), t)])[0])
        return self.value


@dataclass
class Output:
    q: np.ndarray          # joint targets (rad)
    gripper: float         # gripper target (m)
    frozen: bool           # left fist
    clipped: bool          # lifted to stay off the table / clear of the base
    closed: bool           # gripper latched shut
    human: dict            # filtered human angles, for the log and the screen


class ArmCopy:
    def __init__(self, cfg: ArmCopyConfig, gripper: GripperConfig):
        self.cfg = cfg
        g = GripperConfig(**{**vars(gripper), "open_ratio": cfg.pinch_open, "closed_ratio": cfg.pinch_closed,
                             "pos_closed": cfg.pos_closed, "snap_on": cfg.snap_on, "snap_off": cfg.snap_off})
        self.grip = PinchGripper(g)
        self.pos_open, self.pos_closed = g.pos_open, g.pos_closed
        self.curves = [np.array(c, float).T for c in (cfg.shoulder, cfg.elbow, cfg.wrist)]
        self.ch = {j: _Channel(cfg, cfg.deadband_deg, cfg.beta) for j in JOINTS}
        self.left = _Channel(cfg, cfg.base_deadband, cfg.base_beta)
        self.sync(np.array(K.HOME), g.pos_open)

    def sync(self, q, gripper: float) -> None:
        """Start from the robot's present command (on every engage), so nothing jumps."""
        self.q = np.array(q, float)
        self._good = self.q.copy()
        self.gripper = float(gripper)
        for c in (*self.ch.values(), self.left):
            c.reset()
            c.value = None
        self.grip.snapped = self.gripper <= self.pos_closed + 1e-4
        self.frozen = False
        self._fist_t: float | None = None
        self._open_t: float | None = None
        self._anchor: tuple[float, float] | None = None     # (left hand x, joint1) pairs
        self._left_t = -math.inf
        self.clipped = False

    # ---------------------------------------------------------------- parts
    def _fist(self, left_open: float | None, t: float) -> None:
        """Freeze at once-ish on a fist, release only on a clearly open hand. A left hand that is
        not seen changes nothing."""
        c = self.cfg
        if left_open is None:
            return
        want = left_open < c.fist_on if not self.frozen else not left_open > c.fist_off
        if want == self.frozen:
            self._fist_t = None
            return
        self._fist_t = t if self._fist_t is None else self._fist_t
        if t - self._fist_t >= c.fist_hold_s:
            self.frozen, self._fist_t = want, None
            self._anchor = None
            self.left.reset()

    def _base(self, left_x: float | None, t: float) -> float:
        if left_x is None:
            return self.q[0]
        if t - self._left_t > 0.3:             # hand came back: carry on from here
            self._anchor = None
            self.left.reset()
        self._left_t = t
        x = self.left(left_x, t)
        if self._anchor is None:
            self._anchor = (x, self.q[0])
        lo, hi = np.radians(self.cfg.base_limits_deg)
        q1 = self._anchor[1] + math.radians(self.cfg.base_gain_deg) * (x - self._anchor[0])
        if not lo <= q1 <= hi:                 # at the end stop: re-anchor, so turning back acts at once
            q1 = min(max(q1, lo), hi)
            self._anchor = (x, q1)
        return q1

    def _gripper(self, pinch: float | None, t: float) -> None:
        """Continuous opening; once shut it opens only after release_s of an open hand."""
        if pinch is None:
            return
        was = self.grip.snapped
        g = self.grip(pinch)
        if was and not g.snapped:
            self._open_t = t if self._open_t is None else self._open_t
            if t - self._open_t < self.cfg.release_s:
                self.grip.snapped = True       # one flickering frame must not drop the cube
                return
        self._open_t = None
        self.gripper = g.position

    def _clear(self, q) -> bool:
        p = K.fk(q)[0]
        r = math.hypot(p[0] - K.BASE_X, p[1])
        ax, az = K._rot(q[1], K.L1X, K.L1Z)
        bx, bz = K._rot(q[1] + q[2], K.L2, 0.0)
        wrist_z = K.SHOULDER_Z + az + bz       # joint4, the next lowest part
        low = p[2] < self.cfg.z_min or wrist_z < self.cfg.wrist_z_min
        return not low and (r >= self.cfg.r_min or p[2] > self.cfg.base_top)

    def _guard(self, q: np.ndarray) -> np.ndarray:
        """Keep the gripper off the table: lift joint3 just enough (so pressing down rests at
        grasp height). If that is not enough, stay at the last clear pose."""
        self.clipped = not self._clear(q)
        if self.clipped:
            lo = K.DEFAULT_LIMITS[2][0]
            for d in np.radians(np.arange(1.0, 61.0)):
                up = q.copy()
                up[2] = max(lo, q[2] - d)
                if self._clear(up):
                    a, b = d - math.radians(1.0), d
                    for _ in range(8):
                        m = 0.5 * (a + b)
                        up[2] = max(lo, q[2] - m)
                        a, b = (a, m) if self._clear(up) else (m, b)
                    up[2] = max(lo, q[2] - b)
                    q = up
                    break
            else:
                q = np.array([q[0], *self._good[1:]])
        self._good = q.copy()
        return q

    # ---------------------------------------------------------------- one camera frame
    def step(self, arm: dict, t: float) -> Output:
        """`arm`: shoulder, elbow, wrist (deg), pinch, left_x, left_open; None / absent = not seen."""
        self._fist(arm.get("left_open"), t)
        human = {j: self.ch[j](arm.get(j), t) for j in JOINTS}
        if not self.frozen:
            q = self.q.copy()
            q[0] = self._base(arm.get("left_x"), t)
            for i, j in enumerate(JOINTS):
                if human[j] is not None:
                    q[i + 1] = math.radians(np.interp(human[j], *self.curves[i]))
            self.q = self._guard(q)
            self._gripper(arm.get("pinch"), t)
        return Output(self.q.copy(), self.gripper, self.frozen, self.clipped, self.grip.snapped, human)
