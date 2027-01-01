"""UDP round-trip probe between Windows and WSL (or any two hosts).

Run the listener first, then the sender. The listener echoes every packet straight back,
so the sender can count loss and measure round-trip time on its own clock.

    # WSL (from the repo, mounted under /mnt/d/...)
    python3 tools/udp_probe.py --listen --port 5005
    # Windows
    .venv-win\\Scripts\\python tools\\udp_probe.py --send 127.0.0.1:5005 --count 1000

HandFrame mode (Phase 5): count valid HandFrames from the running tracker, no echo:
    python3 tools/udp_probe.py --listen --port 5005 --handframes 10   # 10 s after the first packet

Standard library only (HandFrame mode also uses teleop_core.protocol when it is importable).
"""

from __future__ import annotations

import argparse
import json
import socket
import statistics
import time


def listen_loop(port: int, idle_timeout: float) -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", port))
    print(f"listening on 0.0.0.0:{port} (echo mode); stops {idle_timeout:.0f} s after the last packet")
    count = 0
    while True:
        try:
            data, addr = sock.recvfrom(65535)
        except socket.timeout:
            break
        sock.sendto(data, addr)
        count += 1
        if count == 1:
            print(f"first packet from {addr[0]}:{addr[1]}")
            sock.settimeout(idle_timeout)
    print(f"echoed {count} packets")
    return 0


def handframe_loop(port: int, seconds: float, idle_timeout: float) -> int:
    try:
        from teleop_core.protocol import HandFrame, ProtocolError, decode
    except ImportError:  # plain JSON check only
        HandFrame = ProtocolError = None
        decode = None
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", port))
    sock.settimeout(idle_timeout)
    print(f"listening on 0.0.0.0:{port} for HandFrames; counting {seconds:.0f} s from the first one")
    total = valid = bad = 0
    t_first = None
    keys: set[str] = set()
    while True:
        try:
            data, addr = sock.recvfrom(65535)
        except socket.timeout:
            print(f"no packet for {idle_timeout:.0f} s")
            break
        now = time.monotonic()
        if t_first is None:
            t_first = now
            print(f"first packet from {addr[0]}:{addr[1]}")
        if now - t_first > seconds:
            break
        total += 1
        try:
            if decode is not None:
                f = decode(data)
                ok = isinstance(f, HandFrame) and f.valid
                keys.update(f.keys if isinstance(f, HandFrame) else [])
            else:
                d = json.loads(data)
                ok = d.get("v") == 1 and d.get("valid") is True
        except (ValueError, TypeError):
            bad += 1
            continue
        valid += int(ok)
    span = seconds if t_first is not None else 0.0
    rate = valid / span if span else 0.0
    print(f"received {total} packets in {span:.0f} s: {valid} valid HandFrames ({rate:.1f}/s), "
          f"{bad} undecodable{', keys seen: ' + ', '.join(sorted(keys)) if keys else ''}")
    ok = rate >= 20.0
    print("PASS" if ok else "FAIL", "(need >= 20 valid HandFrames per second)")
    return 0 if ok else 1


def send(dest: str, count: int, rate_hz: float, payload_bytes: int) -> int:
    host, port_s = dest.rsplit(":", 1)
    addr = (host, int(port_s))
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(0.5)
    pad = "x" * max(0, payload_bytes - 40)
    rtts_ms: list[float] = []
    lost = 0
    period = 1.0 / rate_hz if rate_hz > 0 else 0.0
    next_t = time.perf_counter()
    for seq in range(count):
        msg = json.dumps({"seq": seq, "t": time.perf_counter_ns(), "pad": pad}).encode()
        t0 = time.perf_counter_ns()
        sock.sendto(msg, addr)
        while True:
            try:
                data, _ = sock.recvfrom(65535)
            except socket.timeout:
                lost += 1
                break
            if json.loads(data).get("seq") == seq:
                rtts_ms.append((time.perf_counter_ns() - t0) / 1e6)
                break  # stale echoes of earlier packets are skipped
        if period:
            next_t += period
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)

    print(f"sent {count} packets of ~{len(msg)} bytes to {host}:{port_s} at {rate_hz:.0f} Hz")
    print(f"lost {lost} ({100.0 * lost / count:.2f} %)")
    if rtts_ms:
        rtts_ms.sort()
        p95 = rtts_ms[int(0.95 * (len(rtts_ms) - 1))]
        print(f"RTT ms: min {rtts_ms[0]:.3f}  median {statistics.median(rtts_ms):.3f}  p95 {p95:.3f}  max {rtts_ms[-1]:.3f}")
    ok = lost == 0 and bool(rtts_ms) and statistics.median(rtts_ms) < 2.0
    print("PASS" if ok else "FAIL", "(need 0 lost and median RTT < 2 ms)")
    return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--listen", action="store_true", help="echo packets back to the sender")
    mode.add_argument("--send", metavar="HOST:PORT", help="send packets and measure loss and RTT")
    p.add_argument("--port", type=int, default=5005, help="listen port")
    p.add_argument("--count", type=int, default=1000)
    p.add_argument("--rate", type=float, default=100.0, help="send rate in Hz (0 = as fast as possible)")
    p.add_argument("--bytes", type=int, default=600, help="approximate payload size (a HandFrame is ~400-800 bytes)")
    p.add_argument("--idle-timeout", type=float, default=5.0)
    p.add_argument("--handframes", type=float, metavar="SECONDS",
                   help="with --listen: count valid HandFrames for SECONDS instead of echoing")
    a = p.parse_args()
    if a.listen and a.handframes:
        return handframe_loop(a.port, a.handframes, max(a.idle_timeout, 30.0))
    if a.listen:
        return listen_loop(a.port, a.idle_timeout)
    return send(a.send, a.count, a.rate, a.bytes)


if __name__ == "__main__":
    raise SystemExit(main())
