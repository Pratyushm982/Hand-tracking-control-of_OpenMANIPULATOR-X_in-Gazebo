"""UDP bridge: HandFrames from the Windows tracker -> the teleop node, with clock-offset estimation.

`UdpBridge` (plain class, used in-process by teleop_node): a receive thread decodes HandFrames,
keeps the newest frame per arm_id, and every `sync_period` s sends a clock-sync request back to
the address (host and port) the frames come from; the tracker answers on that socket. The offset (tracker clock - bridge clock) comes from
the minimum-round-trip sample of the last `sync_window` exchanges (teleop_core.protocol).

    t_capture on this machine = frame.t_capture_ns - offset_ns

`main()` runs the bridge on its own and republishes every frame as JSON on `hand_frames`
(std_msgs/String) for debugging: ros2 run openx_hand_teleop udp_bridge_node
"""

from __future__ import annotations

import socket
import threading
import time
from collections import deque
from dataclasses import dataclass

from teleop_core.protocol import (HandFrame, ProtocolError, SyncReply, SyncRequest, best_offset,
                                  decode, sync_sample)


_RAW = time.CLOCK_MONOTONIC_RAW
_START = time.time_ns() - time.clock_gettime_ns(_RAW)


def steady_ns() -> int:
    """Clock that neither jumps nor is sped up or slowed down. WSL corrects its wall clock by whole
    seconds while running, and during the timed tries of 2027-01-01 its ordinary monotonic clock ran
    up to 5 % slow against the camera's clock."""
    return _START + time.clock_gettime_ns(_RAW)


@dataclass
class Received:
    frame: HandFrame
    t_arrival_ns: int      # bridge clock
    t_capture_local_ns: int  # capture time converted to the bridge clock (offset applied)
    seq: int               # increases with every frame received for this arm


class UdpBridge:
    def __init__(self, port: int = 5005, sync_period: float = 1.0, sync_window: int = 30):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", port))
        self.sock.settimeout(0.2)
        self.sync_period = sync_period
        self._samples: deque[tuple[float, float]] = deque(maxlen=sync_window)
        self._lock = threading.Lock()
        self._latest: dict[str, Received] = {}
        self._seq = 0
        self._peer: tuple[str, int] | None = None
        self.offset_ns = 0.0
        self.rtt_ns = float('nan')
        self.frames = 0
        self.bad = 0
        self._stop = False
        self._rx = threading.Thread(target=self._receive, name='udp_rx', daemon=True)
        self._tx = threading.Thread(target=self._sync_loop, name='udp_sync', daemon=True)
        self._rx.start()
        self._tx.start()

    # ------------------------------------------------------------------ threads
    def _receive(self) -> None:
        while not self._stop:
            try:
                data, addr = self.sock.recvfrom(65535)
            except (socket.timeout, OSError):
                continue
            t3 = steady_ns()
            try:
                msg = decode(data)
            except ProtocolError:
                self.bad += 1
                continue
            if isinstance(msg, SyncReply):
                off, rtt = sync_sample(msg, t3)
                with self._lock:
                    # an offset is off by at most half its round trip: a bigger difference means one of
                    # the clocks was set (WSL does that), so the older samples are no longer true
                    if self._samples and abs(off - self.offset_ns) > (rtt + self.rtt_ns) / 2 + 1e6:
                        self._samples.clear()
                    self._samples.append((off, rtt))
                    self.offset_ns = best_offset(list(self._samples))
                    self.rtt_ns = min(s[1] for s in self._samples)
                continue
            if not isinstance(msg, HandFrame):
                continue
            with self._lock:
                self._peer = addr
                self._seq += 1
                self.frames += 1
                self._latest[msg.arm_id] = Received(
                    msg, t3, int(msg.t_capture_ns - self.offset_ns), self._seq)

    def _sync_loop(self) -> None:
        while not self._stop:
            peer = self._peer
            if peer is not None:
                try:
                    self.sock.sendto(SyncRequest(steady_ns()).encode(), peer)
                except OSError:
                    pass
            # sync faster until a few samples exist
            time.sleep(self.sync_period if len(self._samples) >= 5 else 0.1)

    # ------------------------------------------------------------------ API
    @property
    def synced(self) -> bool:
        return len(self._samples) > 0

    def latest(self, arm_id: str) -> Received | None:
        with self._lock:
            r = self._latest.get(arm_id)
            if r is not None and self._samples:
                # re-apply the current offset (it improves as sync samples arrive)
                r.t_capture_local_ns = int(r.frame.t_capture_ns - self.offset_ns)
            return r

    def send_to_tracker(self, data: bytes) -> bool:
        """Send a datagram (e.g. a robot Status) back to where the HandFrames come from."""
        peer = self._peer
        if peer is None:
            return False
        try:
            self.sock.sendto(data, peer)
            return True
        except OSError:
            return False

    def close(self) -> None:
        self._stop = True
        self._rx.join(timeout=1.0)
        self._tx.join(timeout=1.0)
        self.sock.close()


def main(argv=None) -> int:
    import json
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String

    rclpy.init(args=argv)
    node = Node('udp_bridge')
    port = node.declare_parameter('port', 5005).value
    bridge = UdpBridge(port)
    pub = node.create_publisher(String, 'hand_frames', 10)
    last = {}

    def tick():
        for arm_id in list(bridge._latest):
            r = bridge.latest(arm_id)
            if r and last.get(arm_id) != r.seq:
                last[arm_id] = r.seq
                d = r.frame.__dict__.copy()
                d['t_capture_local_ns'] = r.t_capture_local_ns
                d['latency_ms'] = (r.t_arrival_ns - r.t_capture_local_ns) / 1e6
                pub.publish(String(data=json.dumps(d)))

    node.create_timer(0.005, tick)
    node.get_logger().info(f'listening for HandFrames on UDP {port}')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        bridge.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
