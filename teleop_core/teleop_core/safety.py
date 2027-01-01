"""No-jump guarantees between the hand and the joint commands.

Follower: every control tick moves each commanded joint toward its target with limited speed
AND acceleration, braking so it stops exactly on the target. Ported from OPEN-X Control
(our_project/core/arm.py, ArmController._follow, MIT, same authors), vectorised.

EngageStateMachine: IDLE -> ENGAGING -> TRACKING <-> HOLD.
- A frame is *confident* when it is valid and both pose and hand confidence pass the minimum.
- ENGAGING needs `reengage_frames` confident frames in a row; any bad frame restarts the count.
- TRACKING -> HOLD when no confident frame arrived for `dropout_s` seconds, or on a hold request.
- HOLD -> ENGAGING on the next confident frame (unless hold is still requested).
Only TRACKING lets new targets through; otherwise the caller keeps the last target (the arm and
the gripper hold where they are). Coming back to TRACKING, the follower slews from the held
command to the new target, so a hand that moved during the dropout never causes a jump.
"""

from __future__ import annotations

from enum import Enum

import numpy as np


class Follower:
    def __init__(self, vmax, amax, initial):
        self.vmax = np.asarray(vmax, dtype=float)
        self.amax = np.asarray(amax, dtype=float)
        self.cmd = np.asarray(initial, dtype=float).copy()
        self.vel = np.zeros_like(self.cmd)
        if not (self.vmax.shape == self.amax.shape == self.cmd.shape):
            raise ValueError("vmax, amax and initial must have the same length")

    def reset(self, position) -> None:
        self.cmd = np.asarray(position, dtype=float).copy()
        self.vel[:] = 0.0

    def stop(self) -> None:
        """Freeze where the command is now (used by HOLD)."""
        self.vel[:] = 0.0

    def step(self, target, dt: float) -> np.ndarray:
        """One tick toward `target`. The per-tick velocity change never exceeds amax*dt and the
        speed never exceeds vmax, also when the target moves every tick (hand tracking): the
        command lands exactly on the target only when it can then stop within one tick.
        Otherwise it keeps a limited velocity and may pass the target by < amax*dt^2 and
        come back (D36; the earlier "snap and zero the velocity" made 9-18 rad/s^2 spikes
        with a moving target)."""
        if dt <= 0:
            return self.cmd.copy()
        target = np.asarray(target, dtype=float)
        for j in range(self.cmd.size):
            vmax, amax = self.vmax[j], self.amax[j]
            ad = amax * dt
            diff = target[j] - self.cmd[j]
            v = self.vel[j]
            v_land = diff / dt            # velocity that lands exactly on the target this tick
            if abs(v_land) <= ad and abs(v_land - v) <= ad + 1e-12:
                self.cmd[j], self.vel[j] = target[j], v_land
                continue
            # Fastest speed from which we can still brake to a stop on the target, in whole
            # ticks of amax*dt (the continuous sqrt(2*a*d) brakes too late at 50 Hz).
            v_stop = ad * (-0.5 + np.sqrt(0.25 + 2.0 * abs(diff) / (ad * dt)))
            v_des = np.copysign(min(vmax, v_stop), diff)
            v += max(-ad, min(ad, v_des - v))
            v = max(-vmax, min(vmax, v))
            self.cmd[j] += v * dt
            self.vel[j] = v
        return self.cmd.copy()


class State(str, Enum):
    IDLE = "IDLE"
    ENGAGING = "ENGAGING"
    TRACKING = "TRACKING"
    HOLD = "HOLD"


class EngageStateMachine:
    def __init__(self, dropout_s: float = 0.15, reengage_frames: int = 5,
                 min_pose_conf: float = 0.5, min_hand_conf: float = 0.5):
        self.dropout_s = dropout_s
        self.reengage_frames = reengage_frames
        self.min_pose_conf = min_pose_conf
        self.min_hand_conf = min_hand_conf
        self.state = State.IDLE
        self.just_engaged = False      # True for the one update that entered TRACKING
        self._good = 0                 # confident frames in a row
        self._last_good_t: float | None = None
        self._has_tracked = False      # once tracked, losing the hand means HOLD, never IDLE

    def confident(self, valid: bool, pose_conf: float, hand_conf: float) -> bool:
        return bool(valid) and pose_conf >= self.min_pose_conf and hand_conf >= self.min_hand_conf

    def on_frame(self, t: float, valid: bool, pose_conf: float, hand_conf: float,
                 hold: bool = False) -> State:
        """Feed one tracker frame (t = its capture time, seconds)."""
        self.just_engaged = False
        ok = self.confident(valid, pose_conf, hand_conf)
        if ok:
            self._last_good_t = t
        if hold:
            self._good = 0
            if self.state in (State.TRACKING, State.ENGAGING) and self._has_tracked:
                self.state = State.HOLD
            elif self.state == State.ENGAGING:
                self.state = State.IDLE
            return self.state
        if self.state == State.TRACKING:
            if not ok and self._timed_out(t):
                self._drop()
            return self.state
        if ok:                                   # IDLE / HOLD / ENGAGING
            self._good += 1
            self.state = State.ENGAGING
            if self._good >= self.reengage_frames:
                self.state, self.just_engaged, self._has_tracked = State.TRACKING, True, True
        else:
            self._good = 0
            if self.state == State.ENGAGING:
                self.state = State.HOLD if self._has_tracked else State.IDLE
        return self.state

    def on_tick(self, t: float) -> State:
        """Call every control tick (t = now, same clock as the frames) so a tracker that stops
        sending entirely still drops TRACKING into HOLD."""
        self.just_engaged = False
        if self.state == State.TRACKING and self._timed_out(t):
            self._drop()
        return self.state

    def force_hold(self) -> State:
        """Leave TRACKING/ENGAGING now (e.g. the "home" key): HOLD once tracked, else IDLE.
        Re-engaging then needs `reengage_frames` confident frames again."""
        self.just_engaged = False
        self._good = 0
        if self.state != State.IDLE or self._has_tracked:
            self.state = State.HOLD if self._has_tracked else State.IDLE
        return self.state

    def _drop(self) -> None:
        self.state, self._good = State.HOLD, 0

    def _timed_out(self, t: float) -> bool:
        return self._last_good_t is None or (t - self._last_good_t) > self.dropout_s
