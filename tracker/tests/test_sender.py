"""HandFrame over local UDP and the clock-sync echo."""

import socket
import time

from hand_tracker.sender import Sender
from teleop_core.protocol import HandFrame, SyncReply, SyncRequest, decode


def _rx():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    s.settimeout(2.0)
    return s


def test_sends_handframe_and_answers_sync():
    rx = _rx()
    port = rx.getsockname()[1]
    tx = Sender(f"127.0.0.1:{port}", listen_port=0)
    try:
        f = HandFrame(arm_id="a1", frame_id=7, t_capture_ns=time.time_ns(), t_landmarks_ns=0, t_send_ns=0,
                      valid=True, pose_conf=0.9, hand_conf=0.8, reach=[0.1, -0.2, 0.3], pitch=0.4,
                      pinch=0.5, keys=["hold"])
        tx.send(f)
        data, addr = rx.recvfrom(4096)
        got = decode(data)
        assert isinstance(got, HandFrame)
        assert got.frame_id == 7 and got.reach == [0.1, -0.2, 0.3] and got.keys == ["hold"]
        assert got.t_send_ns >= got.t_capture_ns

        t0 = time.time_ns()
        rx.sendto(SyncRequest(t0).encode(), addr)
        data, _ = rx.recvfrom(4096)
        t3 = time.time_ns()
        rep = decode(data)
        assert isinstance(rep, SyncReply) and rep.t0 == t0
        assert t0 <= rep.t1 <= rep.t2 <= t3
    finally:
        tx.close()
        rx.close()


def test_no_send_mode_sends_nothing():
    rx = _rx()
    tx = Sender(f"127.0.0.1:{rx.getsockname()[1]}", listen_port=0, enabled=False)
    try:
        tx.send(HandFrame(arm_id="a1", frame_id=1, t_capture_ns=0, t_landmarks_ns=0, t_send_ns=0, valid=False,
                          pose_conf=0, hand_conf=0, reach=[0, 0, 0], pitch=0, pinch=0))
        rx.settimeout(0.3)
        try:
            rx.recvfrom(4096)
            assert False, "something was sent"
        except socket.timeout:
            pass
        assert tx.sent == 0
    finally:
        tx.close()
        rx.close()
