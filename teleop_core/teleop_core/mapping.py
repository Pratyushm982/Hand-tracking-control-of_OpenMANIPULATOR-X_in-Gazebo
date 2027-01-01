"""Human arm features -> robot target (xyz + pitch).

reach = (wrist - shoulder) / arm_length in the person frame (x towards the camera, y the person's
left, z up), so a fully stretched arm has |reach| ~ 1 whatever the person's size. The person faces
the camera and the robot faces away from the base along +x, so person axes map straight onto
robot axes: pushing the hand forward moves the gripper forward (+x), moving it left moves the
gripper left (+y), raising it raises the gripper (+z).

    target = centre + gain * (reach - neutral)      (per axis; gain_neg below neutral if set)

then clipped by the Workspace. Pitch comes from the hand tilt: hand_pitch_flat -> pitch_min and
hand_pitch_down -> pitch_max (linear, clamped). Calibration (teleop_core.calibration) sets
neutral, gain, gain_neg and the two hand pitches per user.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import MappingConfig


@dataclass
class MappedTarget:
    xyz: np.ndarray
    pitch: float


class ArmMapper:
    def __init__(self, cfg: MappingConfig):
        self.cfg = cfg
        self.neutral = np.asarray(cfg.neutral, dtype=float)
        self.centre = np.asarray(cfg.centre, dtype=float)
        self.gain = np.asarray(cfg.gain, dtype=float)
        self.gain_neg = np.asarray(cfg.gain_neg if cfg.gain_neg is not None else cfg.gain, dtype=float)

    def set_neutral(self, reach) -> None:
        """Calibration: the current reach becomes the one that maps to the robot centre."""
        self.neutral = np.asarray(reach, dtype=float)

    def inverse(self, xyz) -> np.ndarray:
        """Robot xyz -> the reach that maps onto it (for the fake tracker's scripts)."""
        d = np.asarray(xyz, dtype=float) - self.centre
        return self.neutral + d / np.where(d >= 0, self.gain, self.gain_neg)

    def clamp_pitch(self, pitch: float) -> float:
        return float(min(max(pitch, self.cfg.pitch_min), self.cfg.pitch_max))

    def robot_pitch(self, hand_pitch: float) -> float:
        c = self.cfg
        u = (hand_pitch - c.hand_pitch_flat) / (c.hand_pitch_down - c.hand_pitch_flat)
        return self.clamp_pitch(c.pitch_min + u * (c.pitch_max - c.pitch_min))

    def __call__(self, reach, hand_pitch: float) -> MappedTarget:
        v = np.asarray(reach, dtype=float)
        if v.shape != (3,) or not np.all(np.isfinite(v)):
            raise ValueError(f"reach must be 3 finite numbers, got {reach!r}")
        d = v - self.neutral
        xyz = self.centre + np.where(d >= 0, self.gain, self.gain_neg) * d
        return MappedTarget(xyz, self.robot_pitch(float(hand_pitch)))
