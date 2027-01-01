"""Check teleop session logs (JSONL from teleop_node). Phase 6 stub of the Phase 8 analysis tool.

    python3 tools/analyze_session.py data/sessions/phase6_live_a1_<time>.jsonl --check all
    python3 tools/analyze_session.py data/sessions --tag phase6_live --check still

Checks (Phase 6 "done when"):
  still     best 10 s window of continuous TRACKING: std of the commanded end-effector position
            (FK of q_cmd) < 2 mm on every axis
  dropout   every HOLD that follows TRACKING and lasts >= 3 s: HOLD reached <= 200 ms after the
            last confident frame arrived (D38; the delay from its capture is printed too); q_cmd and the gripper command do not change during HOLD
  reengage  after every return to TRACKING: max commanded joint speed <= vmax and acceleration
            <= amax (finite differences of q_cmd; small tolerance for float rounding)
  rate      control-tick rate ~= rate_hz (+-5)
  task      (Phase 7) trials started with the r key: time from the reset until the red cube sat
            in the bowl for 1 s (teleop_node's trial_done); PASS = 3 consecutive successes, each
            <= 120 s. With a directory, every matching session is used (oldest first).
--summary: success, time, delay and accuracy of the timed tries in data/trials (tools/trial_report.py).
Standard library + numpy; reads teleop_core.session_log's format.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


def load(path: Path):
    meta, ticks = {}, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except ValueError:
                break  # truncated last line of a killed run
            if d.get("type") == "meta":
                meta = d
            elif d.get("type") == "tick":
                ticks.append(d)
    return meta, ticks


def segments(ticks, state):
    """(start, end) index ranges of consecutive ticks in `state`."""
    out, start = [], None
    for i, t in enumerate(ticks):
        if t["state"] == state and start is None:
            start = i
        elif t["state"] != state and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(ticks)))
    return out


def check_still(meta, ticks, window_s=10.0, limit_mm=2.0):
    T = np.array([t["t"] for t in ticks])
    E = np.array([t["ee_cmd"] for t in ticks], float)
    best = None
    for a, b in segments(ticks, "TRACKING"):
        if T[b - 1] - T[a] < window_s:
            continue
        j = a
        for i in range(a, b):
            while T[i] - T[j] > window_s:
                j += 1
            if T[i] - T[j] >= window_s * 0.98:
                sd = E[j:i + 1].std(axis=0) * 1000
                if best is None or sd.max() < best[0].max():
                    best = (sd, T[j], T[i])
    if best is None:
        print(f"still: no TRACKING stretch of {window_s:.0f} s in the log -> FAIL")
        return False
    sd, ta, tb = best
    ok = bool(np.all(sd < limit_mm))
    print(f"still: best {window_s:.0f} s TRACKING window {ta:.1f}-{tb:.1f} s: EE command std "
          f"x {sd[0]:.2f}  y {sd[1]:.2f}  z {sd[2]:.2f} mm (limit {limit_mm} mm) -> {'PASS' if ok else 'FAIL'}")
    return ok


def check_dropout(meta, ticks, min_hold_s=3.0, limit_ms=200.0):
    T = np.array([t["t"] for t in ticks])
    W = np.array([t["t_wall_ns"] for t in ticks], float) / 1e9
    dropout_s = meta.get("config", {}).get("safety", {}).get("dropout_s", 0.15)
    found, ok = 0, True
    for a, b in segments(ticks, "HOLD"):
        if a == 0 or ticks[a - 1]["state"] != "TRACKING" or any(t.get("homing") for t in ticks[a:b]):
            continue
        if T[b - 1] - T[a] < min_hold_s:
            continue
        found += 1
        # last tick before HOLD that carried a new valid frame = last confident frame seen
        k = a - 1
        while k >= 0 and not (ticks[k]["new"] and ticks[k]["valid"]):
            k -= 1
        # capture time of that frame on the bridge clock = wall time - its age
        cap = W[k] - (ticks[k]["age_ms"] or 0) / 1000 if k >= 0 else W[a]
        arrival = cap + (ticks[k]["latency_ms"] or 0) / 1000 if k >= 0 else W[a]
        to_hold_ms = (W[a] - arrival) * 1000        # what the check limits (D38)
        from_capture_ms = (W[a] - cap) * 1000
        Q = np.array([t["q_cmd"] for t in ticks[a:b]], float)
        G = np.array([t["g_cmd"] for t in ticks[a:b]], float)
        dq = float(np.max(np.abs(Q - Q[0])))
        dg = float(np.max(np.abs(G - G[0])))
        good = to_hold_ms <= limit_ms and dq == 0.0 and dg == 0.0
        ok &= good
        print(f"dropout: HOLD at {T[a]:.1f} s for {T[b - 1] - T[a]:.1f} s: reached {to_hold_ms:.0f} ms after "
              f"the last confident frame arrived ({from_capture_ms:.0f} ms after its capture; "
              f"dropout_s {dropout_s * 1000:.0f} ms, limit {limit_ms:.0f}); "
              f"joint command change {dq:.2e} rad, gripper change {dg:.2e} m -> {'PASS' if good else 'FAIL'}")
    if not found:
        print(f"dropout: no HOLD of >= {min_hold_s:.0f} s after TRACKING in the log -> FAIL")
        return False
    return ok


def check_reengage(meta, ticks, settle_s=4.0):
    safety = meta.get("config", {}).get("safety", {})
    vmax = np.array(safety.get("vmax", [1.0] * 4))
    amax = np.array(safety.get("amax", [2.5] * 4))
    rate = float(meta.get("rate_hz", 50.0))
    dt = 1.0 / rate
    T = np.array([t["t"] for t in ticks])
    Q = np.array([t["q_cmd"] for t in ticks], float)
    found, ok = 0, True
    for a, b in segments(ticks, "TRACKING"):
        if a == 0 or not any(ticks[i]["state"] == "HOLD" for i in range(max(0, a - 50), a)):
            continue
        found += 1
        end = min(b, a + int(settle_s * rate))
        seg = Q[max(0, a - 2):end]
        v = np.diff(seg, axis=0) / dt          # nominal tick dt: the commands are per tick
        acc = np.diff(v, axis=0) / dt
        vm = np.max(np.abs(v), axis=0)
        am = np.max(np.abs(acc), axis=0)
        jump = float(np.max(np.abs(Q[min(end, len(Q) - 1)] - Q[a])))
        good = bool(np.all(vm <= vmax * 1.001) and np.all(am <= amax * 1.001))
        ok &= good
        print(f"reengage: TRACKING again at {T[a]:.1f} s (joints then moved up to {jump:.2f} rad in "
              f"{settle_s:.0f} s): max speed {np.round(vm, 3)} rad/s (vmax {vmax.tolist()}), max accel "
              f"{np.round(am, 2)} rad/s^2 (amax {amax.tolist()}) -> {'PASS' if good else 'FAIL'}")
    if not found:
        print("reengage: no HOLD -> TRACKING transition in the log -> FAIL")
        return False
    return ok


def check_rate(meta, ticks):
    rate = float(meta.get("rate_hz", 50.0))
    T = np.array([t["t"] for t in ticks])
    if len(T) < 10:
        print("rate: too few ticks -> FAIL")
        return False
    hz = (len(T) - 1) / (T[-1] - T[0])
    gaps = np.diff(T)
    ok = abs(hz - rate) <= 5
    print(f"rate: {hz:.1f} ticks/s over {T[-1] - T[0]:.0f} s (target {rate:.0f} +-5), max gap "
          f"{gaps.max() * 1000:.0f} ms -> {'PASS' if ok else 'FAIL'}")
    return ok


def summary(meta, ticks):
    states = {}
    for t in ticks:
        states[t["state"]] = states.get(t["state"], 0) + 1
    lat = [t["latency_ms"] for t in ticks if t.get("new") and t.get("latency_ms") is not None]
    rate = float(meta.get("rate_hz", 50.0))
    print(f"{len(ticks)} ticks ({len(ticks) / rate:.0f} s); states: "
          + ", ".join(f"{k} {v / rate:.1f} s" for k, v in sorted(states.items())))
    if lat:
        print(f"frame latency capture->bridge: median {np.median(lat):.1f} ms, p95 {np.percentile(lat, 95):.1f} ms")


def trials(ticks):
    """[(trial number, seconds, success)] from the per-tick trial fields."""
    out, cur = [], None
    for t in ticks:
        n = t.get("trial", 0)
        if not n:
            continue
        if cur is None or cur[0] != n:
            if cur is not None:
                out.append(cur)
            cur = [n, 0.0, False]
        cur[1] = t.get("trial_s", 0.0)
        cur[2] = cur[2] or bool(t.get("trial_done"))
    if cur is not None:
        out.append(cur)
    return [tuple(c) for c in out]


def check_task(meta, ticks, limit_s=120.0, need=3):
    tr = trials(ticks)
    if not tr:
        print("task: no trials in the log (press r in the tracker window to start one) -> FAIL")
        return False
    run = best = 0
    for n, sec, ok in tr:
        good = ok and sec <= limit_s
        run = run + 1 if good else 0
        best = max(best, run)
        print(f"task: trial {n}: {'SUCCESS' if ok else 'not done'} in {sec:.1f} s"
              f"{'' if good or not ok else ' (over ' + str(int(limit_s)) + ' s)'}")
    ok = best >= need
    print(f"task: {best} consecutive successes <= {limit_s:.0f} s (need {need}) -> {'PASS' if ok else 'FAIL'}")
    return ok


CHECKS = {"still": check_still, "dropout": check_dropout, "reengage": check_reengage, "rate": check_rate,
          "task": check_task}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path", help="a session .jsonl, or a directory (newest matching file is used)")
    ap.add_argument("--tag", default="", help="with a directory: only files starting with this tag")
    ap.add_argument("--check", default="all", choices=["all", *CHECKS])
    ap.add_argument("--summary", action="store_true", help="numbers of the timed tries (Phase 8)")
    ap.add_argument("--figures", default="", help="with --summary: also draw the figures into this folder")
    a = ap.parse_args()
    if a.summary:
        import trial_report
        p = Path(a.path)
        files = sorted(p.glob(f"{a.tag or 'phase8_tries'}*.jsonl")) if p.is_dir() else [p]
        return trial_report.report(files, a.figures or None)
    if a.check == "task" and Path(a.path).is_dir():   # trials can span several sessions
        files = sorted(Path(a.path).glob(f"{a.tag}*.jsonl"), key=lambda x: x.stat().st_mtime)
        ticks_all, meta0 = [], {}
        off = 0
        for fp in files:
            m, tk = load(fp)
            meta0 = meta0 or m
            mx = max((t.get("trial", 0) for t in tk), default=0)
            for t in tk:
                if t.get("trial"):
                    t["trial"] += off
            off += mx
            ticks_all += tk
        print(f"{len(files)} sessions matching {a.tag}*")
        return 0 if check_task(meta0, ticks_all) else 1
    p = Path(a.path)
    if p.is_dir() or not p.exists():
        d = p if p.is_dir() else p.parent
        pattern = f"{a.tag or (p.name if not p.exists() else '')}*.jsonl"
        files = sorted(d.glob(pattern), key=lambda x: x.stat().st_mtime)
        if not files:
            print(f"no session logs matching {d / pattern}")
            return 2
        p = files[-1]
    meta, ticks = load(p)
    print(f"session {p.name}")
    if not ticks:
        print("no ticks")
        return 2
    summary(meta, ticks)
    names = [n for n in CHECKS if n != "task"] if a.check == "all" else [a.check]
    results = [CHECKS[n](meta, ticks) for n in names]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
