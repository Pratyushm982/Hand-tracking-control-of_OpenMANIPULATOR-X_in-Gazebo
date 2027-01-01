"""HandFrame v1 over UDP, plus the clock-sync echo for the ROS bridge.

One UDP socket, bound to `listen_port` (default 5006): HandFrames go out from it to `dest`, and a
background thread answers {"type":"sync"} requests that arrive on it with a sync_reply carrying
this machine's receive (t1) and send (t2) times (time.time_ns, the HandFrame clock). Robot status
messages from the teleop node arrive on the same socket; the newest is kept in `status`.
"""

from __future__ import annotations

import socket
import threading
import time

from teleop_core.protocol import HandFrame, ProtocolError, Status, SyncReply, SyncRequest, decode


class Sender:
    def __init__(self, dest: str = "127.0.0.1:5005", listen_port: int = 5006, enabled: bool = True):
        host, port = dest.rsplit(":", 1)
        self.dest = (host, int(port))
        self.enabled = enabled
        self.sent = 0
        self.sync_replies = 0
        self.status: Status | None = None
        self.status_t = 0.0          # time.monotonic() of the newest status
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if hasattr(socket, "SIO_UDP_CONNRESET"):
            # Windows: without this, a HandFrame sent while nothing listens makes the next
            # recvfrom fail with WSAECONNRESET.
            self.sock.ioctl(socket.SIO_UDP_CONNRESET, False)
        self.sock.bind(("0.0.0.0", listen_port))
        self.sock.settimeout(0.2)
        self._stop = False
        self._thread = threading.Thread(target=self._serve_sync, name="sync", daemon=True)
        self._thread.start()

    def send(self, frame: HandFrame) -> None:
        if not self.enabled:
            return
        frame.t_send_ns = time.time_ns()
        self.sock.sendto(frame.encode(), self.dest)
        self.sent += 1

    def _serve_sync(self) -> None:
        while not self._stop:
            try:
                data, addr = self.sock.recvfrom(4096)
            except (socket.timeout, OSError):
                continue
            t1 = time.time_ns()
            try:
                msg = decode(data)
            except ProtocolError:
                continue
            if isinstance(msg, SyncRequest):
                reply = SyncReply(t0=msg.t0, t1=t1, t2=time.time_ns())
                self.sock.sendto(reply.encode(), addr)
                self.sync_replies += 1
            elif isinstance(msg, Status):
                self.status, self.status_t = msg, time.monotonic()

    def close(self) -> None:
        self._stop = True
        self._thread.join(timeout=1.0)
        self.sock.close()
