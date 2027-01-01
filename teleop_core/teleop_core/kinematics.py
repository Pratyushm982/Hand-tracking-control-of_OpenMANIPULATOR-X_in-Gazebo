"""Closed-form kinematics for the OpenMANIPULATOR-X (4 revolute joints + gripper).

Ported from OPEN-X Control (github.com/Pratyushm982/openmanipulator-x-digital-twin,
our_project/core/kinematics.py, MIT, same authors) and checked against the official ROBOTIS
URDF (ROBOTIS-GIT/open_manipulator, jazzy) by tests/test_kinematics.py::test_fk_matches_urdf.

Frame: the arm base frame = ROBOTIS `world`/`link1` frame (x forward, y left, z up). The tool
point is `end_effector_link` (0.126 m beyond joint4, between the finger pads).

The arm is a base yaw (joint1) followed by a planar 3-link pitch chain (joint2..joint4), so the
task space is (x, y, z, pitch) with pitch = q2 + q3 + q4 = tool angle below horizontal:
    pitch = 0      -> gripper pointing horizontally outwards
    pitch = +pi/2  -> gripper pointing straight down (top grasp)

Geometry (metres, URDF joint origins):
    joint1 (0.012, 0, 0) axis z; joint2 (0, 0, 0.0595) axis y; joint3 (0.024, 0, 0.128) axis y;
    joint4 (0.124, 0, 0) axis y; end_effector (0.126, 0, 0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4")
GRIPPER_JOINT = "gripper_left_joint"

BASE_X = 0.012
SHOULDER_Z = 0.0595
L1X, L1Z = 0.024, 0.128
L1 = math.hypot(L1X, L1Z)
L1_OFFSET = math.atan2(L1X, L1Z)  # tilt of link 1 from vertical at q2 = 0
L2 = 0.124
L3 = 0.126

# URDF limits (rad); gripper_left_joint in metres: -0.011 = closed, 0.020 = open.
DEFAULT_LIMITS = ((-math.pi, math.pi), (-1.5, 1.5), (-1.5, 1.4), (-1.7, 1.97))
GRIPPER_LIMITS = (-0.011, 0.020)
HOME = (0.0, -1.0, 1.0, 0.0)  # ROBOTIS initial_positions.yaml
PITCH_DOWN = math.pi / 2


@dataclass
class IKSolution:
    ok: bool
    q: np.ndarray        # 4 arm joints (rad)
    pitch: float         # tool pitch actually used
    message: str
    error: float = 0.0   # FK residual (m), sanity check


def _rot(theta: float, a: float, c: float) -> tuple[float, float]:
    """Rotate the planar vector (x=a, z=c) about +y by theta (right-handed; +theta tips x down)."""
    return a * math.cos(theta) + c * math.sin(theta), -a * math.sin(theta) + c * math.cos(theta)


def fk(q) -> tuple[np.ndarray, float]:
    """Tool position in the arm base frame and tool pitch for 4 joint angles."""
    q1, q2, q3, q4 = (float(v) for v in q[:4])
    p2 = q2 + q3
    p3 = p2 + q4
    ax, az = _rot(q2, L1X, L1Z)
    bx, bz = _rot(p2, L2, 0.0)
    cx, cz = _rot(p3, L3, 0.0)
    r = ax + bx + cx
    z = SHOULDER_Z + az + bz + cz
    return np.array([BASE_X + r * math.cos(q1), r * math.sin(q1), z]), p3


def fk_batch(Q: np.ndarray) -> np.ndarray:
    """Vectorised tool positions for an (N, 4) array of joint vectors."""
    Q = np.asarray(Q, dtype=float)
    q1, q2, q3, q4 = Q[:, 0], Q[:, 1], Q[:, 2], Q[:, 3]
    p2 = q2 + q3
    p3 = p2 + q4
    r = (L1X * np.cos(q2) + L1Z * np.sin(q2)) + L2 * np.cos(p2) + L3 * np.cos(p3)
    z = SHOULDER_Z + (-L1X * np.sin(q2) + L1Z * np.cos(q2)) - L2 * np.sin(p2) - L3 * np.sin(p3)
    return np.stack([BASE_X + r * np.cos(q1), r * np.sin(q1), z], axis=1)


def within_limits(q, limits=DEFAULT_LIMITS, tol: float = 1e-6) -> bool:
    return all(lo - tol <= float(v) <= hi + tol for v, (lo, hi) in zip(q, limits))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def ik_all(xyz, pitch: float = PITCH_DOWN, limits=DEFAULT_LIMITS) -> list[tuple[np.ndarray, float]]:
    """Every in-limit solution as (q, elbow_sign); elbow_sign +1 = elbow up."""
    x, y, z = (float(v) for v in xyz)
    dx = x - BASE_X
    r = math.hypot(dx, y)
    q1_options = []
    if r < 1e-9:
        q1_options.append((0.0, 0.0))
    else:
        yaw = math.atan2(y, dx)
        q1_options.append((yaw, r))                    # reach forwards
        q1_options.append((_wrap(yaw + math.pi), -r))  # reach over the top / behind
    out = []
    for q1, rr in q1_options:
        wx = rr - L3 * math.cos(pitch)                 # wrist point in the arm plane, from the shoulder
        wz = (z + L3 * math.sin(pitch)) - SHOULDER_Z
        tx, ty = wx, -wz                               # 2-link problem in (x, -z): angles grow downwards
        d = (tx * tx + ty * ty - L1 * L1 - L2 * L2) / (2 * L1 * L2)
        if d > 1.0 + 1e-9 or d < -1.0 - 1e-9:
            continue
        d = max(-1.0, min(1.0, d))
        for sign in (+1.0, -1.0):
            beta = sign * math.acos(d)
            alpha_a = math.atan2(ty, tx) - math.atan2(L2 * math.sin(beta), L1 + L2 * math.cos(beta))
            alpha_b = alpha_a + beta
            q2 = _wrap(alpha_a + math.pi / 2 - L1_OFFSET)
            q3 = _wrap(alpha_b - q2)
            q4 = _wrap(pitch - alpha_b)
            q = np.array([q1, q2, q3, q4])
            if within_limits(q, limits):
                out.append((q, sign))
    return out


def ik(xyz, pitch: float = PITCH_DOWN, limits=DEFAULT_LIMITS, seed=None) -> IKSolution:
    """Exact IK for a tool position and pitch: the in-limit branch closest to ``seed``
    (elbow-up, forward-reaching preferred when there is no seed)."""
    cands = ik_all(xyz, pitch, limits)
    if not cands:
        return IKSolution(False, np.zeros(4), pitch, "Unreachable at this gripper angle.")
    if seed is not None:
        s = np.asarray(seed[:4], dtype=float)
        q = min(cands, key=lambda c: float(np.sum(np.abs(c[0] - s))))[0]
    else:
        q = max(cands, key=lambda c: c[1])[0]
    pos, _ = fk(q)
    err = float(np.linalg.norm(pos - np.asarray(xyz, dtype=float)))
    return IKSolution(True, q, pitch, "Solved.", err)


def ik_auto_pitch(xyz, preferred: float = PITCH_DOWN, limits=DEFAULT_LIMITS, seed=None,
                  min_pitch: float = -0.6, max_pitch: float = math.pi * 0.75,
                  step: float = math.radians(2.5)) -> IKSolution:
    """Try ``preferred`` first, then pitches progressively further from it."""
    sol = ik(xyz, preferred, limits, seed)
    if sol.ok:
        return sol
    n = int(max(preferred - min_pitch, max_pitch - preferred) / step) + 1
    for k in range(1, n + 1):
        for p in (preferred - k * step, preferred + k * step):
            if p < min_pitch or p > max_pitch:
                continue
            sol = ik(xyz, p, limits, seed)
            if sol.ok:
                sol.message = f"Solved at {math.degrees(p):.0f} deg pitch (preferred angle unreachable)."
                return sol
    return IKSolution(False, np.zeros(4), preferred, "Target outside the reachable workspace.")


def ik_guarded(xyz, pitch: float, seed, max_jump: float, limits=DEFAULT_LIMITS,
               auto_pitch: bool = True) -> IKSolution:
    """IK for teleoperation: seeded with the current command, and refused (ok=False) when the
    best solution is more than ``max_jump`` rad away from the seed on any joint. That stops
    elbow/base branch flips from ever reaching the follower as a sudden target change."""
    sol = ik_auto_pitch(xyz, pitch, limits, seed) if auto_pitch else ik(xyz, pitch, limits, seed)
    if not sol.ok or seed is None:
        return sol
    jump = float(np.max(np.abs(sol.q - np.asarray(seed[:4], dtype=float))))
    if jump > max_jump:
        return IKSolution(False, np.asarray(seed[:4], dtype=float), sol.pitch,
                          f"Branch flip refused ({jump:.2f} rad > {max_jump:.2f}).", sol.error)
    return sol
