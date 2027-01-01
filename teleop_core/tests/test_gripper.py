import pytest

from teleop_core.config import GripperConfig
from teleop_core.gripper import PinchGripper


def _ratio(closure, cfg=GripperConfig()):
    return cfg.open_ratio - closure * (cfg.open_ratio - cfg.closed_ratio)


def test_open_hand_opens_gripper():
    g = PinchGripper(GripperConfig())
    c = g(1.2)                      # wider than calibrated open
    assert c.closure == 0.0 and c.position == pytest.approx(GripperConfig().pos_open)


def test_continuous_between_open_and_snap():
    cfg = GripperConfig()
    g = PinchGripper(cfg)
    half = g(_ratio(0.5))
    assert not half.snapped
    assert half.position == pytest.approx((cfg.pos_open + cfg.pos_closed) / 2)


def test_firm_pinch_snaps_closed():
    cfg = GripperConfig()
    g = PinchGripper(cfg)
    c = g(_ratio(0.9))
    assert c.snapped and c.position == cfg.pos_closed


def test_pinch_hysteresis():
    cfg = GripperConfig()
    g = PinchGripper(cfg)
    assert g(_ratio(0.9)).snapped                 # snap on
    for closure in (0.80, 0.70, 0.66):            # noise while holding: stays shut
        c = g(_ratio(closure))
        assert c.snapped and c.position == cfg.pos_closed
    assert not g(_ratio(0.60)).snapped            # clearly relaxed: opens again
    assert not g(_ratio(0.80)).snapped            # below snap_on: does not re-latch
    assert g(_ratio(0.86)).snapped


def test_calibration_ratios():
    g = PinchGripper(GripperConfig())
    g.set_ratios(1.1, 0.2)
    assert g.closure(1.1) == 0.0 and g.closure(0.2) == 1.0
    with pytest.raises(ValueError):
        g.set_ratios(0.2, 0.5)
