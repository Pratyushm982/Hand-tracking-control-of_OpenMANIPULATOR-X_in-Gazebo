"""Fake hand tracker: sends scripted HandFrames over UDP, built from a real Phase 5 bench log.

Lets the bridge + teleop node be tested without a person in front of the camera. The script:
    still   N s: the longest stretch of valid frames from the bench log, replayed in a loop
                 (real webcam noise, no filter)
    covered M s: invalid frames ("hand covered"; the tracker keeps sending)
    far     K s: the same still frames shifted by --far (normalised reach), i.e. the hand comes
                 back somewhere else
It answers clock-sync requests like the real tracker. Runs on Windows or in WSL.

--script pick (D41 table control): instead, walks the hand (with the same real noise) over the
red cube, pinches, waits for the assisted grab, carries the cube over the bowl (with a 1 s
"hand not seen" gap on the way) and opens. Pass the same --calibration as the teleop node.

    python3 tools/fake_tracker.py --bench data/phase5/bench_posehand-fullx2_<time>.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "teleop_core"))
from teleop_core.protocol import HandFrame, ProtocolError, Status, SyncReply, SyncRequest, decode  # noqa: E402


def still_frames(bench: Path, window_s: float = 5.0) -> list[dict]:
    """The stillest `window_s` of consecutive valid frames in the bench log (lowest worst-axis
    reach std), returned forward then backward so looping it has no seam."""
    import numpy as np
    rows = [json.loads(l) for l in open(bench, encoding="utf-8")]
    runs, cur = [], []
    for r in rows:
        if r.get("valid") and r.get("reach") and r.get("pitch") is not None:
            cur.append(r)
        else:
            runs.append(cur)
            cur = []
    runs.append(cur)
    best, best_sd = None, None
    for run in runs:
        if not run:
            continue
        t = np.array([r["t"] for r in run])
        X = np.array([r["reach"] for r in run])
        j = 0
        for i in range(len(run)):
            while t[i] - t[j] > window_s:
                j += 1
            if t[i] - t[j] >= window_s * 0.95:
                sd = X[j:i + 1].std(axis=0).max()
                if best_sd is None or sd < best_sd:
                    best, best_sd = run[j:i + 1], sd
    if best is None:
        raise SystemExit(f"{bench}: no {window_s:.0f} s run of valid frames")
    return best + best[-2:0:-1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bench", type=Path, default=None, help="Phase 5 bench JSONL (default: newest)")
    ap.add_argument("--dest", default="127.0.0.1:5005")
    ap.add_argument("--port", type=int, default=5006, help="local port (sync replies)")
    ap.add_argument("--fps", type=float, default=28.0)
    ap.add_argument("--still", type=float, default=14.0)
    ap.add_argument("--covered", type=float, default=4.0)
    ap.add_argument("--far-s", type=float, default=6.0)
    ap.add_argument("--far", type=float, nargs=3, default=[0.35, -0.45, -0.25])
    ap.add_argument("--pinch", type=float, default=None, help="override pinch ratio (e.g. 0.1 = closed)")
    ap.add_argument("--reset", action="store_true", help="send a reset (new trial) event at the start")
    ap.add_argument("--script", choices=["dropout", "pick", "arm-pick", "arm-replay", "brain", "tries"], default="dropout")
    ap.add_argument("--calibration", default=None, help="data/calibration/<name>.json used by teleop")
    ap.add_argument("--assist", action="store_true", help="pick script: switch assisted grab on first")
    ap.add_argument("--raw-position", action="store_true",
                    help="keep the recorded reach; default shifts the still frames so their mean is "
                         "teleop.yaml's mapping.neutral (robot workspace centre)")
    ap.add_argument("--arm-run", type=Path, default=None, help="arm-* scripts: a data/arm_test/<time> folder (default: newest)")
    ap.add_argument("--miss", type=float, default=0.025, help="brain: pointing error (m)")
    ap.add_argument("--cubes", default="red,green,blue", help="brain: order")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-help", action="store_true", help="brain: switch the robot help off")
    ap.add_argument("--lift-only", action="store_true", help="arm-pick: grab and lift only")
    ap.add_argument("--from-step", default="shoulder", help="arm-replay: first step to play")
    ap.add_argument("--seconds", type=float, default=45.0, help="arm-replay: how much to play")
    a = ap.parse_args()
    brain = a.script in ("brain", "tries")
    arm = a.script.startswith("arm") or brain
    if arm and not brain:
        a.arm_run = a.arm_run or sorted((ROOT / "data" / "arm_test").glob("2*"))[-1]

    bench = a.bench or sorted((ROOT / "data" / "phase5").glob("bench_posehand-full*.jsonl"))[-1]
    frames = [] if arm else still_frames(bench)
    shift = [0.0, 0.0, 0.0]
    if not a.raw_position and not arm:
        from teleop_core.config import load_config
        neutral = load_config().mapping.neutral
        n = len(frames)
        mean = [sum(r["reach"][i] for r in frames) / n for i in range(3)]
        shift = [neutral[i] - mean[i] for i in range(3)]
    host, port = a.dest.rsplit(":", 1)
    dest = (host, int(port))
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", a.port))
    sock.settimeout(0.2)
    stop = False
    got = {"n": 0, "last": None}

    def serve():
        while not stop:
            try:
                data, addr = sock.recvfrom(4096)
            except (socket.timeout, OSError):
                continue
            t1 = time.time_ns()
            try:
                m = decode(data)
            except ProtocolError:
                continue
            if isinstance(m, SyncRequest):
                sock.sendto(SyncReply(m.t0, t1, time.time_ns()).encode(), addr)
            elif isinstance(m, Status):
                got["n"] += 1
                got["last"] = m

    th = threading.Thread(target=serve, daemon=True)
    th.start()
    if arm or a.script == "pick":
        try:
            if brain:
                return run_brain(a, sock, dest, got)
            if arm:
                while got["last"] is None:   # the bridge needs a frame to answer
                    _send_arm(sock, dest, 0, {}, [])
                    time.sleep(0.1)
                time.sleep(0.5)
                return (run_arm_pick(a, sock, dest, got) if a.script == "arm-pick"
                        else run_arm_replay(a, sock, dest, got, a.seconds))
            return run_pick(a, frames, sock, dest, got)
        finally:
            stop = True
            th.join(timeout=1.0)
            sock.close()
    print(f"fake tracker: {len(frames)} still frames (stillest 5 s, ping-pong) from {bench.name}; still {a.still:.0f} s, "
          f"covered {a.covered:.0f} s, far {a.far_s:.0f} s at offset {a.far}")
    plan = [("still", a.still), ("covered", a.covered), ("far", a.far_s)]
    fid, i = 0, 0
    period = 1.0 / a.fps
    t_next = time.perf_counter()
    try:
        for phase, dur in plan:
            print(f"  {phase} for {dur:.0f} s", flush=True)
            t_end = time.perf_counter() + dur
            while time.perf_counter() < t_end:
                r = frames[i % len(frames)]
                i += 1
                reach = [x + d for x, d in zip(r["reach"], shift)]
                valid = phase != "covered"
                if phase == "far":
                    reach = [x + d for x, d in zip(reach, a.far)]
                t_cap = time.time_ns() - 45_000_000  # the real tracker's ~45 ms capture->send
                f = HandFrame(arm_id="a1", frame_id=fid, t_capture_ns=t_cap, t_landmarks_ns=t_cap,
                              t_send_ns=time.time_ns(), valid=valid,
                              pose_conf=0.9 if valid else 0.2, hand_conf=0.9 if valid else 0.0,
                              reach=reach, pitch=float(r["pitch"]),
                              pinch=float(a.pinch if a.pinch is not None else r["pinch"]),
                              keys=["reset:1"] if a.reset and fid < 10 else [])
                sock.sendto(f.encode(), dest)
                fid += 1
                t_next += period
                time.sleep(max(0.0, t_next - time.perf_counter()))
    finally:
        stop = True
        th.join(timeout=1.0)
        sock.close()
    print(f"fake tracker: sent {fid} frames, received {got['n']} status messages; last: {got['last']}")
    return 0


def _send_arm(sock, dest, fid, m, keys):
    t_cap = time.time_ns() - 45_000_000
    ok = m.get("shoulder") is not None
    f = HandFrame(arm_id="a1", frame_id=fid, t_capture_ns=t_cap, t_landmarks_ns=t_cap, t_send_ns=time.time_ns(),
                  valid=ok, pose_conf=0.9 if ok else 0.0, hand_conf=1.0, reach=[0.0] * 3, pitch=0.0, pinch=0.0,
                  arm={k: float(v) for k, v in m.items() if v is not None and k in ARM_KEYS}, keys=keys)
    sock.sendto(f.encode(), dest)


ARM_KEYS = ("shoulder", "elbow", "wrist", "pinch", "left_x", "left_open")


def arm_rows(run: Path) -> list[dict]:
    """A recorded arm test (tools/arm_copy_test.py) as arm-copy measurements."""
    import numpy as np
    rows = [json.loads(l) for l in open(run / "frames.jsonl", encoding="utf-8")]
    for r in rows:                                # early runs stored pinch by palm length
        w = r["right_world"]
        r["m"]["pinch"] = None if w is None else float(
            np.linalg.norm(np.subtract(w[4], w[8])) / np.linalg.norm(np.subtract(w[17], w[5])))
    return rows


def run_arm_replay(a, sock, dest, got, seconds: float) -> int:
    """Real recorded arm, in real time, from --from-step on."""
    rows = arm_rows(a.arm_run)
    t0 = next(r["t"] for r in rows if r["step"] == a.from_step)
    rows = [r for r in rows if 0 <= r["t"] - t0 < seconds]
    start = time.perf_counter()
    for i, r in enumerate(rows):
        time.sleep(max(0.0, r["t"] - t0 - (time.perf_counter() - start)))
        _send_arm(sock, dest, i, r["m"], [])
    print(f"fake tracker: replayed {len(rows)} real frames from {a.arm_run.name}; status {got['n']}")
    return 0


def run_arm_pick(a, sock, dest, got) -> int:
    """Arm-copy mode (D44): a person who bends the right joints to pick the red cube and drop it in
    the bowl, with the noise of the recorded still arm. Nothing in the robot code helps."""
    import numpy as np
    from teleop_core import kinematics as K
    from teleop_core.config import load_config
    c = load_config().arm
    S = [r["m"] for r in arm_rows(a.arm_run) if r["step"] == "left_fist"]
    noise = {k: np.array([m[k] for m in S if m[k] is not None]) for k in ("shoulder", "elbow", "wrist", "left_x")}
    noise = {k: v - np.convolve(np.pad(v, 30, mode="edge"), np.ones(61) / 61, "valid") for k, v in noise.items()}

    q1_start = got["last"].q[0] if got["last"] and got["last"].q else 0.0

    def human(q):                                 # robot joints -> the person's angles
        out = {}
        for k, v in zip(("shoulder", "elbow", "wrist"), np.degrees(q[1:])):
            h, r = np.array(getattr(c, k), float).T
            out[k] = float(np.interp(v, r[::-1], h[::-1]))
        out["left_x"] = math.degrees(q[0] - q1_start) / c.base_gain_deg   # relative to where it starts
        return out

    def pose(xy, z, tilt=0.0):
        s = K.ik((*xy, z), K.PITCH_DOWN - math.radians(tilt))
        if not s.ok:
            raise SystemExit(f"script pose {xy} {z} not reachable")
        return human(s.q)
    cube, bowl, mid = (0.17, 0.06), (0.06, -0.17), (0.17, 0.0)
    hi, O, P = 0.09, 1.5, 0.33
    M, C, L, B = pose(mid, hi), pose(cube, hi), pose(cube, 0.027), pose(bowl, hi)
    S0 = {**M, "left_x": 0.0}                     # the base engages where it is, then turns
    plan = [(1, S0, S0, O), (3, S0, M, O), (3, M, C, O), (1, C, C, O), (2.5, C, L, O), (1.5, L, L, O), (2, L, L, P),
            (3, L, C, P), (1, C, C, P), (6, C, B, P), (2, B, B, P), (2, B, B, O)]
    if a.lift_only:      # grip check: stop 3 s after the lift
        plan = [(1, S0, S0, O), (2, S0, C, O), (1.5, C, L, O), (0.8, L, L, O), (1.2, L, L, P), (2, L, C, P), (3, C, C, P)]
    fid, t_next = 0, time.perf_counter()
    for dur, h0, h1, pinch in plan:
        n = int(dur * a.fps)
        for j in range(n):
            u = (j + 1) / n
            m = {k: h0[k] + u * (h1[k] - h0[k]) + noise[k][fid % len(noise[k])] for k in h0}
            _send_arm(sock, dest, fid, {**m, "pinch": pinch, "left_open": 1.75}, ["reset:1"] if fid < 10 else [])
            fid += 1
            t_next += 1.0 / a.fps
            time.sleep(max(0.0, t_next - time.perf_counter()))
    if not a.lift_only:
        time.sleep(2.0)
    st = got["last"]
    if a.lift_only and st:
        z = st.cubes.get("red_cube", [0, 0, 0])[2]
        print(f"fake tracker: grip check, cube height {z * 1000:.0f} mm: {'HELD' if z > 0.05 else 'DROPPED'}")
    print(f"fake tracker: arm pick, {fid} frames, {got['n']} status; red cube {st.cubes.get('red_cube') if st else '?'}"
          f" in bowl: {st.in_bowl if st else '?'}")
    return 0


def run_brain(a, sock, dest, got) -> int:
    """Brain mode (D46): an imprecise person. Points `--miss` metres beside each cube, closes the hand,
    goes to the bowl (also imprecisely) and opens. Includes 0.6 s without a visible hand mid-grab."""
    import numpy as np
    rng = np.random.default_rng(a.seed)
    cubes = dict(red=(0.17, 0.06), green=(0.19, -0.04), blue=(0.10, 0.15))
    state = dict(fid=0, t=time.perf_counter(), p=np.array([0.15, 0.0]), wob=np.zeros(2))

    def send(closed, seen=True, keys=()):
        s = state
        s["wob"] = 0.97 * s["wob"] + rng.normal(0, 0.0006, 2)      # slow drift, about 2.5 mm
        x, y = s["p"] + s["wob"] + rng.normal(0, 0.0015, 2)        # plus jitter
        t_cap = time.time_ns() - 45_000_000
        arm = {"x": float(x), "y": float(y), "closed": float(closed)} if seen else {}
        sock.sendto(HandFrame(arm_id="a1", frame_id=s["fid"], t_capture_ns=t_cap, t_landmarks_ns=t_cap,
                              t_send_ns=time.time_ns(), valid=seen, pose_conf=0.9 if seen else 0.0, hand_conf=0.9,
                              reach=[0.0] * 3, pitch=0.0, pinch=0.0, arm=arm, keys=list(keys)).encode(), dest)
        s["fid"] += 1
        s["t"] += 1 / a.fps
        time.sleep(max(0.0, s["t"] - time.perf_counter()))

    def go(to, dur, closed):
        p0 = state["p"].copy()
        n = int(dur * a.fps)
        for i in range(n):
            state["p"] = p0 + (i + 1) / n * (np.asarray(to) - p0)
            send(closed)

    def until(cond, limit, closed, lose=False):
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < limit:
            if cond(got["last"]):
                return True
            dt = time.perf_counter() - t0
            send(closed, seen=not (lose and 0.8 < dt < 1.4))
        return False

    while got["last"] is None:
        send(False, seen=False)
    if a.script == "tries":
        for _ in range(10):
            send(False, keys=["reset:1"])
        t_end = time.perf_counter() + a.seconds
        while time.perf_counter() < t_end and not got["last"].trial_label.startswith("DONE"):
            if not until(lambda s: "CLOSE" in s.hint or "over a cube" in s.hint, 12, False):
                break
            ang = rng.uniform(0, 2 * math.pi)
            go(np.array(cubes["red"]) + a.miss * np.array([math.cos(ang), math.sin(ang)]), rng.uniform(1.0, 1.8), False)
            until(lambda s: False, 0.8, False)
            if until(lambda s: s.assist.endswith("CARRY"), 12, True):
                go((0.075, -0.155), rng.uniform(1.2, 2.0), True)
                until(lambda s: s.target == "bowl", 4, True)
                until(lambda s: False, 1.0, True)
            until(lambda s: "well done" in s.hint or "missed" in s.hint or s.trial_label.startswith("DONE"), 8, False)
            until(lambda s: "well done" not in s.hint, 5, False)
        print("fake tracker: tries:", got["last"].trial_label, "|", got["last"].hint)
        return 0
    keys = ["reset:1"] + (["assist:1"] if a.no_help else [])
    for _ in range(10):
        send(False, keys=keys)
    ok = {}
    for name in a.cubes.split(","):
        ang = rng.uniform(0, 2 * math.pi)
        miss = a.miss * np.array([math.cos(ang), math.sin(ang)])
        go(np.array(cubes[name]) + miss, 1.5, False)
        until(lambda s: False, 1.2, False)
        t0 = time.perf_counter()
        held = until(lambda s: s.assist.endswith("CARRY"), 14, True, lose=True)
        t_grab = time.perf_counter() - t0
        if held:
            go((0.075, -0.155), 1.5, True)
            until(lambda s: s.target == "bowl", 4, True)
            until(lambda s: False, 1.5, True)
            until(lambda s: s.assist.endswith("FREE"), 6, False)
        else:
            until(lambda s: s.assist.endswith("FREE"), 6, False)
        c = got["last"].cubes.get(name + "_cube", [9, 9, 9])
        ok[name] = math.hypot(c[0] - 0.06, c[1] + 0.17) < 0.05
        print(f"  {name}: pointed {a.miss * 1000:.0f} mm beside it -> {'held' if held else 'NOT held'} "
              f"({t_grab:.1f} s), {'IN BOWL' if ok[name] else 'not in bowl'} {c}", flush=True)
    print(f"fake tracker: brain{' (help off)' if a.no_help else ''}: {sum(ok.values())}/{len(ok)} cubes in the bowl")
    return 0


def run_pick(a, frames, sock, dest, got) -> int:
    import numpy as np
    from teleop_core import calibration as CAL
    from teleop_core.assist import PlanarMapper
    from teleop_core.config import load_config
    cfg = load_config()
    if a.calibration:
        CAL.apply(cfg, CAL.load(ROOT / "data" / "calibration" / f"{a.calibration}.json"))
    pm = PlanarMapper(cfg.mapping)
    g = cfg.gripper
    OPEN, PINCH = g.open_ratio * 1.15, g.closed_ratio * 0.6
    X = np.array([r["reach"] for r in frames])
    noise = X - X.mean(axis=0)
    cube, bowl, mid = (0.17, 0.06), (0.06, -0.17), tuple(cfg.mapping.centre[:2])
    # (seconds, xy from, xy to, pinch ratio, hand seen)
    keys = ["reset:1"] if a.reset else []
    to_reach = pm.inverse
    if cfg.mapping.mode == "direct":
        from teleop_core.mapping import ArmMapper
        am = ArmMapper(cfg.mapping)
        to_reach = am.inverse
    plan = [(3.0, mid, mid, OPEN, True), (3.0, mid, cube, OPEN, True), (1.5, cube, cube, OPEN, True),
            (5.0, cube, cube, PINCH, True), (2.0, cube, mid, PINCH, True), (1.0, mid, mid, PINCH, False),
            (2.0, mid, bowl, PINCH, True), (1.5, bowl, bowl, PINCH, True), (3.0, bowl, bowl, OPEN, True)]
    if cfg.mapping.mode == "direct":
        hi, lo = 0.09, cfg.assist.grasp_z
        m3, c3, c_lo, b3 = (*mid, hi), (*cube, hi), (*cube, lo), (*bowl, hi)
        if a.assist:      # hand stays at hover height; the assistant goes down and up
            keys = keys + ["assist:2"]
            plan = [(s, (*p0, hi), (*p1, hi), pn, h) for s, p0, p1, pn, h in plan]
        else:             # the hand itself lowers, pinches, lifts
            plan = [(3.0, m3, m3, OPEN, True), (3.0, m3, c3, OPEN, True), (3.0, c3, c_lo, OPEN, True),
                    (2.0, c_lo, c_lo, OPEN, True), (2.0, c_lo, c_lo, PINCH, True),
                    (3.0, c_lo, c3, PINCH, True), (3.0, c3, m3, PINCH, True),
                    (1.0, m3, m3, PINCH, False), (3.0, m3, b3, PINCH, True),
                    (2.0, b3, b3, PINCH, True), (3.0, b3, b3, OPEN, True)]
    if cfg.mapping.mode == "hand":      # D43: hold still, then pinch near the cube and drop it
        from teleop_core.config import MappingConfig
        from teleop_core.mapping import ArmMapper
        h = cfg.hand
        to_reach = ArmMapper(MappingConfig(neutral=[0, 0, 0], centre=h.centre, gain=h.gain)).inverse
        m, c = (h.centre[0], h.centre[1], 0.09), (cube[0] - 0.015, cube[1] - 0.015, 0.08)
        b = (*bowl, 0.09)
        mid = (m[0], m[1])
        plan = [(3.0, m, m, OPEN, True), (6.0, m, m, OPEN, True), (3.0, m, c, OPEN, True),
                (2.0, c, c, OPEN, True), (7.0, c, c, PINCH, True), (2.0, c, m, PINCH, True),
                (1.0, m, m, PINCH, False), (3.0, m, b, PINCH, True), (3.0, b, b, PINCH, True),
                (3.0, b, b, OPEN, True)]
    print(f"fake tracker: pick script, {sum(p[0] for p in plan):.0f} s, cube {cube} -> bowl {bowl}")
    fid, i, period = 0, 0, 1.0 / a.fps
    t_next = time.perf_counter()
    for k, (dur, p0, p1, pinch, hand) in enumerate(plan):
        n = max(1, int(dur * a.fps))
        ees = []
        for j in range(n):
            if j > n // 2 and got["last"] is not None:
                ees.append(got["last"].ee)
            u = (j + 1) / n
            xy = tuple(x0 + u * (x1 - x0) for x0, x1 in zip(p0, p1))
            reach = to_reach(xy) + noise[i % len(noise)]
            i += 1
            t_cap = time.time_ns() - 45_000_000
            f = HandFrame(arm_id="a1", frame_id=fid, t_capture_ns=t_cap, t_landmarks_ns=t_cap,
                          t_send_ns=time.time_ns(), valid=True, pose_conf=0.9,
                          hand_conf=0.9 if hand else 0.0, reach=[float(v) for v in reach],
                          pitch=0.0, pinch=float(pinch) if hand else 0.0, hand_ok=hand,
                          keys=keys if fid < 10 else [])
            sock.sendto(f.encode(), dest)
            fid += 1
            t_next += period
            time.sleep(max(0.0, t_next - time.perf_counter()))
        st = got["last"]
        if k == 1 and ees:
            print(f"  STILL hand, last 3 s: arm moved {np.round(np.ptp(np.array(ees), axis=0) * 1000, 1)} mm peak to peak")
        print(f"  step {k}: {dur:.1f} s to {np.round(p1, 3)} pinch {pinch:.2f} hand {hand} -> robot "
              f"{st.state if st else '?'} {st.assist if st else ''} ee {st.ee if st else ''} "
              f"in_bowl {st.in_bowl if st else ''}", flush=True)
    time.sleep(2.0)
    st = got["last"]
    print(f"fake tracker: sent {fid} frames, {got['n']} status; red cube {st.cubes.get('red_cube') if st else '?'}"
          f" in bowl: {st.in_bowl if st else '?'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
