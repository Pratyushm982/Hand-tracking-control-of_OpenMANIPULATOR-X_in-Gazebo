import numpy as np
import pytest

from teleop_core.filters import ConstantVelocityKalman, OneEuroFilter, OneEuroVector


def _times(n, hz=30.0):
    return np.arange(n) / hz


def test_one_euro_first_sample_passthrough():
    f = OneEuroFilter(1.0, 0.0)
    assert f(0.42, 0.0) == 0.42


def test_one_euro_reduces_jitter_at_rest():
    rng = np.random.default_rng(0)
    noisy = 0.2 + rng.normal(0, 0.003, 300)     # 3 mm jitter, hand still
    f = OneEuroFilter(mincutoff=1.0, beta=2.0)
    out = np.array([f(x, t) for x, t in zip(noisy, _times(300))])
    assert np.std(out[60:]) < 0.35 * np.std(noisy[60:])
    assert abs(np.mean(out[60:]) - 0.2) < 0.002


def test_one_euro_step_response_converges():
    f = OneEuroFilter(mincutoff=1.0, beta=2.0)
    t = _times(90)
    out = [f(0.0 if k < 10 else 0.1, tk) for k, tk in enumerate(t)]
    assert out[9] == 0.0
    assert 0.0 < out[12] < 0.1          # smoothed, not a jump
    assert out[-1] == pytest.approx(0.1, abs=1e-3)


def test_one_euro_beta_cuts_lag():
    t = _times(60)
    ramp = 0.5 * t                       # 0.5 m/s hand motion
    slow, fast = OneEuroFilter(1.0, 0.0), OneEuroFilter(1.0, 5.0)
    lag_slow = ramp[-1] - [slow(x, tk) for x, tk in zip(ramp, t)][-1]
    lag_fast = ramp[-1] - [fast(x, tk) for x, tk in zip(ramp, t)][-1]
    assert lag_fast < 0.5 * lag_slow


def test_one_euro_ignores_repeated_timestamp():
    f = OneEuroFilter(1.0, 0.0)
    f(0.0, 0.0)
    a = f(1.0, 0.1)
    assert f(5.0, 0.1) == a


def test_one_euro_vector_and_reset():
    f = OneEuroVector(3, 1.0, 0.0)
    assert np.allclose(f([1, 2, 3], 0.0), [1, 2, 3])
    f.reset()
    assert np.allclose(f([4, 5, 6], 1.0), [4, 5, 6])


def test_kalman_tracks_ramp_and_smooths():
    rng = np.random.default_rng(1)
    t = _times(200)
    truth = np.stack([0.3 * t, np.zeros_like(t), 0.1 + 0 * t], axis=1)
    meas = truth + rng.normal(0, 0.003, truth.shape)
    k = ConstantVelocityKalman(3, q=5.0, r=0.003 ** 2)
    out = np.array([k(z, tk) for z, tk in zip(meas, t)])
    err_out = np.abs(out[50:] - truth[50:]).mean()
    err_in = np.abs(meas[50:] - truth[50:]).mean()
    assert err_out < err_in


def test_median_window_drops_single_outlier():
    import numpy as np
    from teleop_core.filters import MedianWindow
    m = MedianWindow(3)
    out = [m([v, 0.0]) for v in (0.0, 0.0, 5.0, 0.0, 0.0)]
    assert max(o[0] for o in out) == 0.0
    assert np.allclose(MedianWindow(1)([1.0, 2.0]), [1.0, 2.0])


def test_deadband_holds_small_moves_and_follows_big_ones():
    import numpy as np
    from teleop_core.filters import Deadband
    d = Deadband(0.005)
    assert np.allclose(d([0.0, 0.0, 0.0]), 0.0)
    assert np.allclose(d([0.004, 0.0, 0.0]), 0.0)          # inside the band: no motion
    assert np.allclose(d([-0.003, 0.002, 0.0]), 0.0)
    y = d([0.105, 0.0, 0.0])                                # big move: follows at band distance
    assert np.allclose(y, [0.100, 0.0, 0.0])
    d.reset()
    assert np.allclose(d([1.0, 1.0, 1.0]), 1.0)
