import numpy as np
import pytest

from teleop_core import kinematics as K
from teleop_core.config import SafetyConfig, WorkspaceConfig
from teleop_core.safety import EngageStateMachine, Follower, State
from teleop_core.workspace import Workspace

DT = 1 / 50


def _follower(start=K.HOME):
    s = SafetyConfig()
    return Follower(s.vmax, s.amax, start), np.array(s.vmax), np.array(s.amax)


def test_follower_no_jump():
    """A 0.3 m jump of the hand target never moves any joint more than vmax*dt per tick."""
    w = Workspace(WorkspaceConfig())
    a, _, _ = w.reachable_target([0.12, -0.15, 0.08], 1.2)
    b, sol_b, _ = w.reachable_target([0.12 + 0.3 * 0.6, 0.15, 0.08 + 0.3 * 0.2], 0.6)
    sol_a = K.ik(a, 1.2)
    assert np.linalg.norm(b - a) > 0.29
    f, vmax, amax = _follower(sol_a.q)
    prev = f.cmd.copy()
    prev_v = np.zeros(4)
    for _ in range(400):
        cmd = f.step(sol_b.q, DT)
        step = np.abs(cmd - prev)
        assert np.all(step <= vmax * DT + 1e-12)
        v = (cmd - prev) / DT
        arriving = np.isclose(cmd, sol_b.q, atol=1e-12)
        # Acceleration limited too; the single arrival tick may brake up to 2*amax*dt because the
        # remaining distance is rarely a whole number of braking steps.
        limit = np.where(arriving, 2 * amax * DT, amax * DT)
        assert np.all(np.abs(v - prev_v) <= limit + 1e-9)
        prev, prev_v = cmd, v
    assert np.allclose(f.cmd, sol_b.q, atol=1e-9)                # and it arrives exactly


def test_follower_holds_when_target_still():
    f, _, _ = _follower()
    for _ in range(50):
        out = f.step(K.HOME, DT)
    assert np.allclose(out, K.HOME) and np.allclose(f.vel, 0)


def test_follower_reverses_smoothly():
    f, vmax, amax = _follower(np.zeros(4))
    for _ in range(20):
        f.step(np.full(4, 1.0), DT)
    v0 = f.vel.copy()
    f.step(np.full(4, -1.0), DT)
    assert np.all(np.abs(f.vel - v0) <= amax * DT + 1e-9)       # no instant reversal


def _feed(sm, t, ok=True, hold=False):
    return sm.on_frame(t, ok, 0.9 if ok else 0.0, 0.9 if ok else 0.0, hold=hold)


def test_engage_needs_n_confident_frames():
    sm = EngageStateMachine(reengage_frames=5)
    assert sm.state == State.IDLE
    for k in range(4):
        assert _feed(sm, k / 30) == State.ENGAGING
    assert _feed(sm, 4 / 30) == State.TRACKING and sm.just_engaged
    sm2 = EngageStateMachine(reengage_frames=5)
    for k in range(3):
        _feed(sm2, k / 30)
    assert _feed(sm2, 3 / 30, ok=False) == State.IDLE           # bad frame restarts the count


def test_hold_on_dropout():
    sm = EngageStateMachine(dropout_s=0.15, reengage_frames=5)
    t = 0.0
    for _ in range(5):
        _feed(sm, t)
        t += 1 / 30
    assert sm.state == State.TRACKING
    last_good = t - 1 / 30
    _feed(sm, last_good + 0.10, ok=False)
    assert sm.state == State.TRACKING                          # short blip tolerated
    _feed(sm, last_good + 0.16, ok=False)
    assert sm.state == State.HOLD
    # Tracker silent entirely: the control tick alone also drops to HOLD.
    sm2 = EngageStateMachine(dropout_s=0.15, reengage_frames=1)
    _feed(sm2, 0.0)
    assert sm2.on_tick(0.1) == State.TRACKING
    assert sm2.on_tick(0.2) == State.HOLD


def test_hold_request_and_low_confidence():
    sm = EngageStateMachine(reengage_frames=1, min_hand_conf=0.6)
    _feed(sm, 0.0)
    assert sm.on_frame(0.03, True, 0.9, 0.9, hold=True) == State.HOLD
    assert sm.on_frame(0.06, True, 0.9, 0.9, hold=True) == State.HOLD   # stays while held
    assert sm.on_frame(0.09, True, 0.9, 0.5) == State.HOLD             # hand conf too low
    assert sm.on_frame(0.12, True, 0.9, 0.9) == State.TRACKING


def test_reengage_ramp():
    """Hand lost, moves far, comes back: no jump, then smooth convergence to the new target."""
    s = SafetyConfig()
    sm = EngageStateMachine(s.dropout_s, s.reengage_frames)
    f = Follower(s.vmax, s.amax, K.HOME)
    old_target = np.array(K.HOME)
    new_target = K.ik([0.15, 0.18, 0.05], 1.2).q
    t, target, cmds = 0.0, old_target, []
    for k in range(200):                         # 4 s at 50 Hz
        ok = not (20 <= k < 60)                  # tracking lost for 0.8 s
        state = sm.on_frame(t, ok, 0.9 if ok else 0, 0.9 if ok else 0)
        if state == State.TRACKING:
            target = new_target if k >= 60 else old_target
        if state == State.HOLD:
            f.stop()
        cmds.append(f.step(target, DT) if state != State.HOLD else f.cmd.copy())
        t += DT
    cmds = np.array(cmds)
    steps = np.abs(np.diff(cmds, axis=0))
    assert np.all(steps <= np.array(s.vmax) * DT + 1e-12)
    assert np.allclose(cmds[25:60], cmds[25])                  # frozen during HOLD
    assert np.allclose(cmds[-1], new_target, atol=1e-6)


def test_follower_shape_check():
    with pytest.raises(ValueError):
        Follower([1, 1], [1, 1, 1], [0, 0])


def test_force_hold_needs_reengage():
    from teleop_core.safety import EngageStateMachine, State
    sm = EngageStateMachine(dropout_s=0.15, reengage_frames=3)
    t = 0.0
    for _ in range(3):
        t += 0.033
        sm.on_frame(t, True, 0.9, 0.9)
    assert sm.state == State.TRACKING
    assert sm.force_hold() == State.HOLD
    t += 0.033
    assert sm.on_frame(t, True, 0.9, 0.9) == State.ENGAGING
    for _ in range(2):
        t += 0.033
        sm.on_frame(t, True, 0.9, 0.9)
    assert sm.state == State.TRACKING and sm.just_engaged
    fresh = EngageStateMachine()
    assert fresh.force_hold() == State.IDLE


def _vel_acc(cmds, dt):
    import numpy as np
    c = np.asarray(cmds)
    v = np.diff(c, axis=0) / dt
    return v, np.diff(v, axis=0) / dt


def test_follower_moving_target_respects_limits():
    """Hand-like target: noisy random walk updated every ~2 ticks (28 fps vs 50 Hz)."""
    import numpy as np
    from teleop_core.safety import Follower
    rng = np.random.default_rng(1)
    dt, vmax, amax = 0.02, np.array([1.0, 1.0, 1.0, 1.0]), np.array([2.5, 2.5, 2.5, 2.5])
    f = Follower(vmax, amax, np.zeros(4))
    tgt, cmds = np.zeros(4), [f.cmd.copy()]
    for k in range(3000):
        if k % 2 == 0:
            tgt = tgt + rng.normal(0, 0.01, 4)
        if k == 1500:
            tgt = tgt + np.array([1.2, -0.9, 0.7, -1.0])   # far re-acquire
        cmds.append(f.step(tgt, dt))
    v, a = _vel_acc(cmds, dt)
    assert np.all(np.abs(v) <= vmax * (1 + 1e-9))
    assert np.all(np.abs(a) <= amax * (1 + 1e-6))


def test_follower_settles_exactly_and_stays():
    import numpy as np
    from teleop_core.safety import Follower
    dt = 0.02
    for d in (0.0003, 0.01, 0.137, 0.5, 2.0):
        f = Follower([1.0], [2.5], [0.0])
        cmds = [f.cmd.copy()]
        for _ in range(400):
            cmds.append(f.step([d], dt))
        assert f.cmd[0] == d and f.vel[0] == 0.0
        v, a = _vel_acc(cmds, dt)
        assert np.max(np.abs(a)) <= 2.5 * (1 + 1e-6)
        assert np.max(np.asarray(cmds)) <= d + 2.5 * dt * dt + 1e-12   # overshoot < amax*dt^2
