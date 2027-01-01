import ast
import json
from pathlib import Path

import numpy as np
import pytest

from teleop_core import config as C
from teleop_core import protocol as P
from teleop_core.session_log import SessionLogger, read_session


def _frame(**kw):
    base = dict(arm_id="a1", frame_id=7, t_capture_ns=1_000_000_000, t_landmarks_ns=1_020_000_000,
                t_send_ns=1_021_000_000, valid=True, pose_conf=0.93, hand_conf=0.88,
                reach=[0.41, -0.05, -0.12], pitch=0.7, pinch=0.33, keys=["h"])
    base.update(kw)
    return P.HandFrame(**base)


def test_protocol_roundtrip():
    f = _frame()
    data = f.encode()
    assert len(data) < 1024
    g = P.decode(data)
    assert g == f
    assert P.decode(_frame(arm_id="a2", raw={"lm": [1, 2]}).encode()).raw == {"lm": [1, 2]}


@pytest.mark.parametrize("mutate,msg", [
    (lambda d: d.update(v=2), "version"),
    (lambda d: d.update(reach=[0.1, 0.2]), "reach"),
    (lambda d: d.update(pitch="x"), "pitch"),
    (lambda d: d.update(valid=1), "valid"),
    (lambda d: d.update(arm_id=""), "arm_id"),
    (lambda d: d.update(type="nope"), "type"),
])
def test_protocol_rejects_bad_frames(mutate, msg):
    d = json.loads(_frame().encode())
    mutate(d)
    with pytest.raises(P.ProtocolError, match=msg):
        P.decode(json.dumps(d).encode())


def test_protocol_rejects_garbage_and_nan():
    with pytest.raises(P.ProtocolError):
        P.decode(b"\xff\x00not json")
    with pytest.raises(ValueError):
        _frame(pitch=float("nan")).encode()


def test_clock_sync_offset():
    # Tracker clock is 5 ms ahead; one-way delays 0.3 ms and 0.5 ms, tracker turnaround 0.1 ms.
    off, t0 = 5_000_000, 10_000_000_000
    t1 = t0 + 300_000 + off
    t2 = t1 + 100_000
    t3 = (t2 - off) + 500_000
    req = P.decode(P.SyncRequest(t0).encode())
    assert req == P.SyncRequest(t0)
    rep = P.decode(P.SyncReply(t0, t1, t2).encode())
    o, rtt = P.sync_sample(rep, t3)
    assert rtt == 800_000
    assert abs(o - off) <= 100_000           # error is half the path asymmetry
    assert P.best_offset([(1.0, 2e6), (o, rtt), (3.0, 5e6)]) == o


def test_session_log_roundtrip(tmp_path):
    path = SessionLogger.new_path(tmp_path, "a1")
    with SessionLogger(path, {"config": C.TeleopConfig().to_dict(), "clock_offset_ns": 12.5}) as log:
        for k in range(3):
            log.log(t=k * 0.02, q_cmd=np.array([0.1, 0.2, 0.3, 0.4]), state="TRACKING", n=np.int64(k))
    meta, ticks = read_session(path)
    assert meta["clock_offset_ns"] == 12.5 and meta["arm_id"] == "a1"
    assert meta["config"]["safety"]["dropout_s"] == 0.15
    assert [t["n"] for t in ticks] == [0, 1, 2] and ticks[0]["q_cmd"] == [0.1, 0.2, 0.3, 0.4]
    with pytest.raises(FileExistsError):
        SessionLogger(path)
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"type":"tick","t":')            # crashed mid-line
    assert len(read_session(path)[1]) == 3


def test_config_loads_and_validates(tmp_path):
    cfg = C.load_config()
    assert cfg.rate_hz == 50 and len(cfg.safety.vmax) == 4
    bad = tmp_path / "bad.yaml"
    bad.write_text("gripper:\n  snap_on: 0.5\n  snap_off: 0.7\n")
    with pytest.raises(ValueError, match="snap"):
        C.load_config(bad)
    with pytest.raises(ValueError, match="unknown"):
        C.from_dict({"safety": {"dropout": 1}})


def test_teleop_core_imports_no_ros_or_vision():
    """Layout rule: teleop_core must never import rclpy, mediapipe or cv2."""
    pkg = Path(__file__).resolve().parents[1] / "teleop_core"
    banned = {"rclpy", "mediapipe", "cv2"}
    for py in pkg.glob("*.py"):
        for node in ast.walk(ast.parse(py.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            assert not {n.split(".")[0] for n in names} & banned, py.name


def test_status_roundtrip():
    from teleop_core.protocol import Status, decode
    s = Status("a1", "TRACKING", [0.1, 0.0, 0.05], 0.7, True, {"red_cube": [0.17, 0.06, 0.015]}, 2, 12.5, False)
    assert decode(s.encode()) == s
