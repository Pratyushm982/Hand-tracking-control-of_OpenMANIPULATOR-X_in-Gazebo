import numpy as np
import pytest

from teleop_core import calibration as C
from teleop_core.config import load_config, validate
from teleop_core.mapping import ArmMapper


def _captures():
    n = [0.45, -0.20, -0.10]
    cap = {p: {"reach": list(n), "pitch": 0.6, "pinch": 0.6} for p in C.POSES}
    cap["far"]["reach"] = [0.85, -0.20, -0.10]
    cap["left"]["reach"] = [0.45, 0.15, -0.10]
    cap["right"]["reach"] = [0.45, -0.60, -0.10]
    cap["low"]["reach"] = [0.45, -0.20, -0.40]
    cap["flat"] = dict(cap["neutral"], pitch=0.1)
    cap["down"] = dict(cap["neutral"], pitch=1.3)
    cap["open"]["pinch"], cap["pinch"]["pinch"] = 1.0, 0.2
    return cap


def test_derived_mapping_hits_the_targets():
    cap = _captures()
    cfg = load_config()
    C.apply(cfg, C.derive(cap))
    validate(cfg)
    m = ArmMapper(cfg.mapping)
    cn = m(cap["neutral"]["reach"], 0.1).xyz
    assert cn[0] == pytest.approx(C.CENTRE[0], abs=1e-3) and cn[2] == pytest.approx(C.CENTRE[2], abs=1e-3)
    assert C.RIGHT_Y < cn[1] < C.LEFT_Y
    assert cfg.mapping.gain[1] == cfg.mapping.gain_neg[1]
    assert m(cap["far"]["reach"], 0.1).xyz[0] == pytest.approx(C.FAR_X, abs=1e-3)
    assert m(cap["left"]["reach"], 0.1).xyz[1] == pytest.approx(C.LEFT_Y, abs=1e-3)
    assert m(cap["right"]["reach"], 0.1).xyz[1] == pytest.approx(C.RIGHT_Y, abs=1e-3)
    assert m(cap["low"]["reach"], 0.1).xyz[2] == pytest.approx(C.LOW_Z, abs=1e-3)
    assert m(cap["neutral"]["reach"], 0.1).pitch == pytest.approx(cfg.mapping.pitch_min)
    assert m(cap["neutral"]["reach"], 1.3).pitch == pytest.approx(cfg.mapping.pitch_max)
    assert cfg.gripper.open_ratio < 1.0 and cfg.gripper.closed_ratio > 0.2


def test_bad_calibration_is_refused():
    cap = _captures()
    cap["far"]["reach"] = [0.47, -0.20, -0.10]
    with pytest.raises(C.CalibrationError, match="far"):
        C.derive(cap)
    cap = _captures()
    cap["pinch"]["pinch"] = 0.95
    with pytest.raises(C.CalibrationError, match="pinch"):
        C.derive(cap)


def test_save_load_roundtrip(tmp_path):
    cap = _captures()
    d = C.derive(cap)
    p = C.save(tmp_path / "me.json", "me", cap, d)
    assert C.load(p)["mapping"] == d["mapping"]


def test_tilt_poses_are_optional():
    cap = _captures()
    cap.pop("flat", None), cap.pop("down", None)
    m = C.derive(cap)["mapping"]
    assert "hand_pitch_flat" not in m and "planar_person_z" in m
