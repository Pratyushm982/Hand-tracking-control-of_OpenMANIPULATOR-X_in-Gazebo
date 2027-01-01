import numpy as np
import pytest

from teleop_core import kinematics as K
from teleop_core.assist import GrabAssist, Phase, PlanarMapper
from teleop_core.config import AssistConfig, MappingConfig, load_config

DT = 0.02


def run(a, seconds, xy=(0.15, 0.0), grab=None):
    out = None
    for _ in range(int(round(seconds / DT))):
        out = a.step(DT, xy, grab)
    return out


def make():
    return GrabAssist(AssistConfig(), pos_open=0.019, pos_closed=-0.010)


def test_planar_axes_and_clamp():
    m = PlanarMapper(MappingConfig())
    c = m.cfg
    lo = m([0.5, c.planar_person_y[0], c.planar_person_z[0]])
    hi = m([0.5, c.planar_person_y[1], c.planar_person_z[1]])
    assert np.allclose(lo, [c.planar_robot_x[0], c.planar_robot_y[0]])
    assert np.allclose(hi, [c.planar_robot_x[1], c.planar_robot_y[1]])
    # depth (reach x) is ignored; beyond the range clamps
    assert np.allclose(m([0.1, 5, 5]), m([0.9, 5, 5])) and np.allclose(m([0, 5, 5]), hi)
    # raising the hand moves the gripper further out; moving it left moves it left
    a, b = m([0.5, 0.0, 0.0]), m([0.5, 0.1, 0.2])
    assert b[0] > a[0] and b[1] > a[1]


def test_planar_inverse_roundtrip():
    m = PlanarMapper(MappingConfig())
    for xy in [(0.17, 0.06), (0.06, -0.17), (0.10, 0.15)]:
        assert np.allclose(m(m.inverse(xy)), xy, atol=1e-9)


def test_full_grab_and_drop_cycle():
    a = make()
    out = run(a, 0.5)
    assert out.phase == Phase.HOVER and out.gripper == 0.019 and out.xyz[2] == pytest.approx(0.09)
    out = run(a, 0.1, grab=True)
    assert out.phase == Phase.LOWER and out.xy_locked
    # moving the hand while lowering does not move the gripper
    out = run(a, 2.0, xy=(0.20, 0.1), grab=True)
    assert np.allclose(out.xyz[:2], [0.15, 0.0])
    out = run(a, 1.5, grab=True)
    assert out.phase in (Phase.LIFT, Phase.CARRY) and out.gripper == -0.010
    out = run(a, 2.0, xy=(0.06, -0.17), grab=True)
    assert out.phase == Phase.CARRY and out.xyz[2] == pytest.approx(0.09)
    assert np.allclose(out.xyz[:2], [0.06, -0.17])       # carrying follows the hand
    out = run(a, 0.1, xy=(0.06, -0.17), grab=False)
    assert out.phase == Phase.DROP and out.gripper == 0.019
    out = run(a, 0.6, xy=(0.06, -0.17), grab=False)
    assert out.phase == Phase.HOVER


def test_reaches_grasp_height_before_closing():
    a = make()
    a.step(DT, (0.15, 0.0), True)
    zs, closed_at = [], None
    for i in range(300):
        o = a.step(DT, (0.15, 0.0), True)
        zs.append(o.xyz[2])
        if o.gripper < 0 and closed_at is None:
            closed_at = o.xyz[2]
    assert closed_at == pytest.approx(0.028)
    assert max(abs(np.diff(zs))) <= 0.06 * DT + 1e-12     # ramps at z_speed, never jumps


def test_open_hand_while_lowering_aborts():
    a = make()
    run(a, 0.5, grab=True)
    out = run(a, 0.1, grab=False)
    assert out.phase == Phase.LIFT and out.gripper == 0.019
    out = run(a, 2.0, grab=False)
    assert out.phase == Phase.HOVER


def test_lost_hand_keeps_the_cube():
    a = make()
    run(a, 4.0, grab=True)
    assert a.phase == Phase.CARRY
    out = run(a, 3.0, grab=None)
    assert out.phase == Phase.CARRY and out.gripper == -0.010


def test_default_hover_and_grasp_points_are_reachable_pointing_down():
    cfg = load_config()
    a = cfg.assist
    for xy in [(0.17, 0.06), (0.19, -0.04), (0.10, 0.15), (0.06, -0.17)]:
        for z in (a.hover_z, a.grasp_z):
            assert K.ik((xy[0], xy[1], z), K.PITCH_DOWN).ok, (xy, z)
