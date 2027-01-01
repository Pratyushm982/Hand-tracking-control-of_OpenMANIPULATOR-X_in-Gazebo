import numpy as np

from teleop_core import kinematics as K
from teleop_core.config import load_config
from teleop_core.hand import Grab, SnapGrab, StillLock
from teleop_core.workspace import Workspace

DT = 0.02
CUBES = {"red_cube": [0.17, 0.06, 0.0145]}


def lock():
    return StillLock(0.008, 0.018, 0.35, (0.5, 1.0, 1.0))


def test_jitter_locks_exactly_and_a_real_move_unlocks():
    L, rng = lock(), np.random.default_rng(0)
    base = np.array([0.14, 0.0, 0.08])
    out = [L(base + rng.normal(0, 0.002, 3), i * DT) for i in range(200)]
    assert L.locked and np.ptp(np.array(out[60:]), axis=0).max() == 0.0
    moved = L(base + [0, 0.05, 0], 200 * DT)
    assert not L.locked and abs(moved[1] - 0.05) < 1e-9


def test_slow_real_motion_is_followed():
    L = lock()
    for i in range(300):
        out = L([0.14, 0.0002 * i, 0.08], i * DT)     # 1 cm/s
    assert abs(out[1] - 0.0002 * 299) <= 0.019


def grabber():
    return SnapGrab(load_config().hand, 0.019, -0.010)


def run(s, seconds, target, grab, cubes=CUBES):
    for _ in range(int(round(seconds / DT))):
        out = s.step(DT, target, grab, cubes)
    return out


def test_speed_limit():
    s = grabber()
    p0 = s.p.copy()
    p, _, _ = s.step(DT, (0.05, -0.18, 0.14), None, {})
    assert np.linalg.norm(p - p0) <= s.cfg.speed * DT + 1e-12


def test_pinch_near_cube_grabs_carries_and_drops():
    s = grabber()
    run(s, 2, (0.155, 0.045, 0.10), False)
    p, g, ph = run(s, 6, (0.155, 0.045, 0.10), True)
    assert ph == Grab.CARRY and g == -0.010 and np.allclose(p[:2], [0.17, 0.06], atol=0.02)
    p, g, ph = run(s, 4, (0.06, -0.17, 0.03), True)
    assert p[2] >= s.cfg.hover_z - 1e-9 and np.allclose(p[:2], [0.06, -0.17])   # never drags
    p, g, ph = run(s, 0.5, (0.06, -0.17, 0.09), False)
    assert ph == Grab.FREE and g == 0.019


def test_grasps_at_the_cube_even_if_the_hand_is_off():
    s = grabber()
    run(s, 2, (0.15, 0.04, 0.12), False)
    lowest = (9, None)
    for _ in range(300):
        p, g, ph = s.step(DT, (0.15, 0.04, 0.12), True, CUBES)
        if p[2] < lowest[0]:
            lowest = (p[2], p[:2])
    assert abs(lowest[0] - s.cfg.grasp_z) < 1e-9 and np.allclose(lowest[1], [0.17, 0.06])


def test_pinch_away_from_cubes_just_closes():
    s = grabber()
    run(s, 2, (0.10, -0.05, 0.10), False)
    p, g, ph = run(s, 1, (0.10, -0.05, 0.10), True)
    assert ph == Grab.FREE and g == -0.010 and np.allclose(p, [0.10, -0.05, 0.10])


def test_the_whole_hand_region_is_reachable_pointing_down():
    cfg = load_config()
    h = cfg.hand
    ws = Workspace(h.workspace(), centre=h.centre)
    for x in np.linspace(*h.x, 9):
        for y in np.linspace(*h.y, 9):
            for z in (h.grasp_z, h.hover_z, h.z[1]):
                p = ws.clip_box([x, y, z])
                assert K.ik(p, K.PITCH_DOWN).ok, p
    for p in ([0.17, 0.06], [0.19, -0.04], [0.10, 0.15], [0.06, -0.17]):
        assert np.allclose(ws.clip_box([*p, h.hover_z])[:2], p), p


def test_a_flicker_of_open_does_not_cancel_or_drop():
    s = grabber()
    run(s, 2, (0.165, 0.055, 0.10), False)
    s.step(DT, (0.165, 0.055, 0.10), True, CUBES)
    run(s, 0.2, (0.165, 0.055, 0.10), False)
    assert s.phase in (Grab.ALIGN, Grab.LOWER)
    run(s, 6, (0.165, 0.055, 0.10), True)
    assert s.phase == Grab.CARRY
    run(s, 0.2, (0.165, 0.055, 0.10), False)
    assert s.phase == Grab.CARRY and s.closed
