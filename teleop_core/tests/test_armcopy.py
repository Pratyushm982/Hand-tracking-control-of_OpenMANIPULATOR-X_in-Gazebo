"""Arm-copy mode (D44): joints follow the person's joints, hold still, freeze, and stay off the table."""
import math

import numpy as np
import pytest

from teleop_core import kinematics as K
from teleop_core.armcopy import ArmCopy
from teleop_core.config import GripperConfig, TeleopConfig
from teleop_core.protocol import HandFrame, decode

DT = 1 / 28
REST = dict(shoulder=-10.0, elbow=70.0, wrist=15.0, pinch=1.5, left_x=0.7, left_open=1.75)


class Rig:
    def __init__(self):
        self.a = ArmCopy(TeleopConfig().arm, GripperConfig())
        self.t = 0.0

    def run(self, s, noise=0.0, seed=0, **over):
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(round(s / DT)):
            m = {**REST, **over}
            for k in ("shoulder", "elbow", "wrist"):
                if m[k] is not None:
                    m[k] += rng.normal(0, noise)
            self.t += DT
            out.append(self.a.step(m, self.t))
        return out


def test_each_human_joint_moves_its_own_robot_joint_the_same_way():
    for j, (name, d) in enumerate((("shoulder", 15), ("elbow", 20), ("wrist", 20)), start=1):
        r = Rig()
        q0 = r.run(2)[-1].q
        q1 = r.run(2, **{name: REST[name] + d})[-1].q
        moved = np.degrees(q1 - q0)
        assert moved[j] < -8                         # lifting: robot joints lift with negative angles
        assert np.abs(np.delete(moved, j)).max() < 0.1


def test_wide_arm_range_uses_wide_joint_range():
    r = Rig()
    q = [r.run(3, shoulder=s, elbow=e, wrist=w)[-1].q for s, e, w in
         ((28, 130, 80), (28, 0, -20), (-25, 90, 15))]     # a straight low arm would meet the table
    assert np.all(np.degrees(np.ptp(q, axis=0))[1:] > [70, 90, 90])


def test_still_arm_gives_an_exactly_still_robot():
    r = Rig()
    r.run(3, noise=0.5)
    q = np.array([o.q for o in r.run(6, noise=0.5, seed=1)])
    assert np.ptp(q, axis=0).max() == 0.0


def test_left_hand_turns_base_from_where_it_is():
    r = Rig()
    r.a.sync([0.4, *K.HOME[1:]], 0.019)
    assert r.run(1)[-1].q[0] == pytest.approx(0.4)
    assert r.run(2, left_x=1.2)[-1].q[0] > 0.4 + math.radians(25)


def test_left_fist_freezes_everything_and_reanchors_the_base():
    r = Rig()
    r.run(2)
    q = r.run(1, left_open=0.8)[-1].q
    o = r.run(2, left_open=0.8, left_x=0.0, shoulder=-25, elbow=20, pinch=0.3)
    assert o[-1].frozen and np.ptp([x.q for x in o], axis=0).max() == 0 and not o[-1].closed
    o = r.run(2, left_x=0.0)[-1]
    assert not o.frozen and o.q[0] == pytest.approx(q[0])      # the base did not jump


def test_missing_hands_keep_their_joints():
    r = Rig()
    a = r.run(2)[-1]
    b = r.run(1, wrist=None, pinch=None, left_x=None, left_open=None, elbow=90)[-1]
    assert b.q[3] == a.q[3] and b.q[0] == a.q[0] and b.gripper == a.gripper and b.q[2] < a.q[2]


def test_never_into_the_table():
    r, c = Rig(), TeleopConfig().arm
    for s in (-40, -25, -10):
        for e in (0, 15, 40):
            for w in (-30, 0, 30):
                q = r.run(1, shoulder=s, elbow=e, wrist=w)[-1].q
                assert K.fk(q)[0][2] >= c.z_min - 1e-6 and K.within_limits(q)


def test_pinch_shuts_and_a_flicker_does_not_open():
    r = Rig()
    assert r.run(1)[-1].gripper == pytest.approx(0.019)
    assert r.run(0.5, pinch=0.35)[-1].closed
    assert r.run(0.15, pinch=1.5)[-1].closed
    assert r.run(0.2, pinch=0.35)[-1].closed
    assert not r.run(1, pinch=1.5)[-1].closed


def test_arm_angles_survive_the_packet():
    f = HandFrame("a1", 1, 1, 1, 1, True, 0.9, 1.0, [0, 0, 0], 0.0, 0.0, arm={"shoulder": -3.5, "left_x": 0.7})
    assert decode(f.encode()).arm == {"shoulder": -3.5, "left_x": 0.7}
