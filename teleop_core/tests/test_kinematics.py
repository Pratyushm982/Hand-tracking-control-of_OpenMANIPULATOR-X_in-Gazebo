"""Kinematics checked against the official ROBOTIS URDF (tests/fixtures/open_manipulator_x.urdf)."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from teleop_core import kinematics as K

URDF = Path(__file__).parent / "fixtures" / "open_manipulator_x.urdf"


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(axis, a):
    x, y, z = axis / np.linalg.norm(axis)
    c, s, C = math.cos(a), math.sin(a), 1 - math.cos(a)
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def _urdf_chain(tip="end_effector_link"):
    """Joints from the root to `tip`, parsed generically from the URDF."""
    root = ET.parse(URDF).getroot()
    by_child = {}
    for j in root.findall("joint"):
        o = j.find("origin")
        xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
        rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
        ax = j.find("axis")
        axis = np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else np.zeros(3)
        by_child[j.find("child").get("link")] = dict(
            name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"),
            xyz=xyz, R=_rpy(*rpy), axis=axis)
    chain, link = [], tip
    while link in by_child:
        chain.append(by_child[link])
        link = by_child[link]["parent"]
    return chain[::-1]


def _urdf_fk(chain, q):
    T = np.eye(4)
    qi = dict(zip(K.JOINT_NAMES, q))
    for j in chain:
        A = np.eye(4)
        A[:3, :3] = j["R"]
        A[:3, 3] = j["xyz"]
        T = T @ A
        if j["type"] == "revolute":
            M = np.eye(4)
            M[:3, :3] = _axis_angle(j["axis"], qi[j["name"]])
            T = T @ M
    return T


def _random_q(rng, n):
    lo = np.array([l for l, _ in K.DEFAULT_LIMITS])
    hi = np.array([h for _, h in K.DEFAULT_LIMITS])
    return lo + (hi - lo) * rng.random((n, 4))


def test_urdf_limits_match_module():
    root = ET.parse(URDF).getroot()
    lim = {j.get("name"): (float(j.find("limit").get("lower")), float(j.find("limit").get("upper")))
           for j in root.findall("joint") if j.find("limit") is not None}
    for name, (lo, hi) in zip(K.JOINT_NAMES, K.DEFAULT_LIMITS):
        assert lim[name] == pytest.approx((lo, hi), abs=1e-5)
    assert lim[K.GRIPPER_JOINT] == pytest.approx(K.GRIPPER_LIMITS)


def test_fk_matches_urdf():
    chain = _urdf_chain()
    assert [j["name"] for j in chain if j["type"] == "revolute"] == list(K.JOINT_NAMES)
    rng = np.random.default_rng(0)
    for q in _random_q(rng, 500):
        T = _urdf_fk(chain, q)
        pos, pitch = K.fk(q)
        assert np.allclose(pos, T[:3, 3], atol=1e-6)
        # Tool x-axis direction from pitch and yaw: (cos p cos q1, cos p sin q1, -sin p)
        tool_x = np.array([math.cos(pitch) * math.cos(q[0]), math.cos(pitch) * math.sin(q[0]), -math.sin(pitch)])
        assert np.allclose(tool_x, T[:3, 0], atol=1e-9)


def test_fk_batch_matches_fk():
    Q = _random_q(np.random.default_rng(1), 200)
    P = K.fk_batch(Q)
    for q, p in zip(Q, P):
        assert np.allclose(K.fk(q)[0], p, atol=1e-12)


def test_home_pose():
    chain = _urdf_chain()
    pos, pitch = K.fk(K.HOME)
    assert np.allclose(pos, _urdf_fk(chain, K.HOME)[:3, 3], atol=1e-9)
    assert pitch == pytest.approx(0.0)
    assert pos == pytest.approx([0.1673, 0.0, 0.1489], abs=1e-4)


def test_ik_roundtrip():
    rng = np.random.default_rng(2)
    solved = 0
    for q in _random_q(rng, 500):
        pos, pitch = K.fk(q)
        sol = K.ik(pos, pitch, seed=q)
        if sol.ok:
            solved += 1
            assert sol.error < 1e-9
            assert K.fk(sol.q)[1] == pytest.approx(pitch, abs=1e-9)
    assert solved >= 450  # the rest sit near wrap-around edges of joint1


BOTH = ((0.24, 0.0, 0.21), 0.6)   # a target where both elbow branches are inside the limits


def test_ik_both_elbows():
    sols = K.ik_all(*BOTH)
    assert {sg for _, sg in sols} == {1.0, -1.0}
    for q, _ in sols:
        assert np.allclose(K.fk(q)[0], BOTH[0], atol=1e-9)


def test_ik_unreachable():
    assert not K.ik((0.6, 0.0, 0.1), 0.0).ok
    assert not K.ik_auto_pitch((0.6, 0.0, 0.1)).ok


def test_ik_auto_pitch_relaxes():
    target = (0.33, 0.0, 0.05)        # too far to reach pointing straight down
    assert not K.ik(target, K.PITCH_DOWN).ok
    sol = K.ik_auto_pitch(target, K.PITCH_DOWN)
    assert sol.ok and sol.pitch < K.PITCH_DOWN
    assert sol.error < 1e-9


def test_ik_seed_picks_nearest_branch():
    sols = K.ik_all(*BOTH)
    for q, _ in sols:
        assert np.allclose(K.ik(*BOTH, seed=q).q, q)
    assert np.allclose(K.ik(*BOTH).q, [q for q, sg in sols if sg > 0][0])  # elbow up without a seed


def test_ik_guarded_refuses_branch_flip():
    sols = K.ik_all(*BOTH)
    down = [q for q, sg in sols if sg < 0][0]
    near = K.ik_guarded(BOTH[0], BOTH[1], seed=down, max_jump=0.3)
    assert near.ok and np.allclose(near.q, down)
    # (0.20, 0, 0.10) at 0.6 rad has only the elbow-up solution, far from `down`.
    sol = K.ik_guarded((0.20, 0.0, 0.10), 0.6, seed=down, max_jump=0.3, auto_pitch=False)
    assert not sol.ok and "flip" in sol.message
    assert np.allclose(sol.q, down)
