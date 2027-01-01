"""`python -m hand_tracker`: webcam -> MediaPipe -> features -> HandFrame over UDP.

    python -m hand_tracker --dest 127.0.0.1:5005              # run with the preview window
    python -m hand_tracker --no-send --bench 300              # Phase 5 bench: FPS, latency, still-hand noise
    python -m hand_tracker --backend holistic --bench 300
    python -m hand_tracker --calibrate --user me                # Phase 7: ~40 s guided calibration

In bench mode press s in the window once your hand is still: the next --still seconds are the
still-hand window (without s, it starts --settle s after the first valid frame).

Keys in the preview window: q / Esc quit, space toggles hold, h sends "home", r sends "reset"
(cubes back + new trial), p pauses sending. The top-right map shows the robot from its status.
HandFrame keys: "hold" while hold is on; one-shot events are sent as "<name>:<n>" in 10
consecutive frames (UDP may drop one), the receiver acts once per n.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

from teleop_core.protocol import HandFrame

from . import overlay
from . import window as win
from .camera import Camera
from .features import FeatureExtractor, arm_copy, brain_hand, hand_only
from .landmarks import make_backend
from .pipeline import Pipeline
from .sender import Sender


def _pct(a, q):
    return float(np.percentile(a, q)) if len(a) else math.nan


def bench_report(rows: list[dict], wall_s: float, cam_fps: float, settle_s: float, still_s: float,
                 still_start: float | None = None) -> bool:
    n = len(rows)
    total = np.array([r["ms_total"] for r in rows])
    model = np.array([r["ms_model"] for r in rows])
    wait = np.array([r["ms_wait"] for r in rows])
    feat = np.array([r["ms_feat"] for r in rows])
    valid = [r for r in rows if r["valid"]]
    fps = n / wall_s if wall_s > 0 else 0.0
    print(f"\nbench: {n} frames in {wall_s:.1f} s -> {fps:.1f} FPS (camera delivers {cam_fps:.1f}), "
          f"{len(valid)} valid ({100 * len(valid) / max(1, n):.0f} %)")
    print(f"  capture->model start  median {np.median(wait):5.1f} ms  p95 {_pct(wait, 95):5.1f}")
    print(f"  model                 median {np.median(model):5.1f} ms  p95 {_pct(model, 95):5.1f}")
    print(f"  features              median {np.median(feat):5.2f} ms  p95 {_pct(feat, 95):5.2f}")
    print(f"  capture->features     median {np.median(total):5.1f} ms  p95 {_pct(total, 95):5.1f}")
    ok_rate = fps >= 20.0 and float(np.median(total)) <= 50.0
    print(f"  rate/latency check (>= 20 FPS, median <= 50 ms): {'PASS' if ok_rate else 'FAIL'}")

    ok_still = False
    if valid:
        t0 = still_start if still_start is not None else valid[0]["t"] + settle_s
        how = "from the s key" if still_start is not None else f"starting {settle_s:.0f} s after the first valid frame"
        win = [r for r in valid if t0 <= r["t"] <= t0 + still_s]
        span = (win[-1]["t"] - win[0]["t"]) if len(win) > 1 else 0.0
        if len(win) >= 20 and span >= 0.8 * still_s:
            R = np.array([r["reach"] for r in win])
            P = np.degrees([r["pitch"] for r in win])
            Q = np.array([r["pinch"] for r in win])
            F = np.array([r["fore"] for r in win], dtype=float)
            sr = R.std(axis=0)
            print(f"  still hand ({len(win)} valid frames over {span:.1f} s, {how}; no filter):")
            print(f"    reach std  fwd {sr[0]:.4f}  left {sr[1]:.4f}  up {sr[2]:.4f}   (mean "
                  f"{R[:, 0].mean():+.2f} {R[:, 1].mean():+.2f} {R[:, 2].mean():+.2f})")
            print(f"    pitch std  {P.std():.2f} deg (mean {P.mean():+.1f})   pinch std {Q.std():.3f} (mean {Q.mean():.2f})")
            # frame-to-frame jitter: std of first differences / sqrt(2) = white-noise level, not
            # inflated by slow drift of a hand held up in the air
            jr = np.diff(R, axis=0).std(axis=0) / math.sqrt(2)
            jp = float(np.diff(P).std() / math.sqrt(2))
            print(f"    jitter     fwd {jr[0]:.4f}  left {jr[1]:.4f}  up {jr[2]:.4f}   pitch {jp:.2f} deg")
            if np.all(np.isfinite(F)):
                B = 0.5 * (R[:, 0] + np.sign(R[:, 0]) * F)
                print(f"    depth: world-z forward std {sr[0]:.4f} vs foreshortening forward std {F.std():.4f}"
                      f" vs 50/50 blend std {B.std():.4f} (info only; world-z is what is sent)")
            ok_still = bool(np.all(sr <= 0.02)) and P.std() <= 3.0
            print(f"  still-hand check (reach std <= 0.02, pitch std <= 3 deg): {'PASS' if ok_still else 'FAIL'}")
        else:
            print(f"  still hand: only {len(win)} valid frames in the window; keep the arm up and visible "
                  f"for {settle_s + still_s:.0f} s (or use a larger N)")
    else:
        print("  still hand: no valid frames (right arm and hand not seen)")
    return ok_rate and ok_still


def _bench_mode(args, rows, still_start) -> str:
    if not args.bench:
        return ""
    if still_start is None:
        return f"[bench {len(rows)}/{args.bench}: press s when still]"
    left = still_start + args.still - time.perf_counter()
    return f"[HOLD STILL {left:.1f} s]" if left > 0 else f"[bench {len(rows)}/{args.bench}: done]"


def _save_bench(rows: list[dict], backend: str) -> None:
    """Every bench frame to data/phase5/bench_<backend>_<time>.jsonl (data/ is not committed)."""
    import json
    from pathlib import Path
    out = Path(__file__).resolve().parents[2] / "data" / "phase5"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"bench_{backend}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    with open(path, "x", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                                for k, v in r.items()}) + "\n")
    print(f"bench log: {path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hand_tracker", description=__doc__.splitlines()[0])
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--no-record", action="store_true", help="arm mode: do not save the run to data/recordings/")
    ap.add_argument("--backend", default="brain",
                    help="brain (default, D46: one hand points, the robot grabs) | arm (D44: copies your arm's joints) | hand (D43) | holistic | posehand-lite | posehand-full (add -nocrop to skip the hand crop)")
    ap.add_argument("--dest", default="127.0.0.1:5005", help="where HandFrames go (the ROS bridge)")
    ap.add_argument("--listen-port", type=int, default=5006, help="local UDP port (clock-sync echo)")
    ap.add_argument("--workers", type=int, default=2, help="parallel model instances (1 = no pipelining)")
    ap.add_argument("--no-send", action="store_true")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--arm-id", default="a1")
    ap.add_argument("--arm-length", type=float, default=None, help="fixed arm length (m); else running median")
    ap.add_argument("--bench", type=int, metavar="N", default=0, help="process N frames, then print the report")
    ap.add_argument("--settle", type=float, default=2.0, help="bench: s after the first valid frame before the still window")
    ap.add_argument("--still", type=float, default=5.0, help="bench: still-hand window length (s)")
    ap.add_argument("--calibrate", action="store_true", help="guided calibration -> data/calibration/<user>.json")
    ap.add_argument("--user", default="me", help="calibration name")
    args = ap.parse_args(argv)

    import cv2  # after argparse so --help is fast

    cam = Camera(args.camera, args.width, args.height)
    backend = Pipeline(lambda: make_backend(args.backend), cam, workers=args.workers)
    sender = Sender(args.dest, args.listen_port, enabled=not args.no_send)
    feats = FeatureExtractor(arm_length=args.arm_length)
    print(f"hand_tracker: camera {cam.size[0]}x{cam.size[1]} ({cam.backend}), backend {backend.name}, "
          f"{'not sending' if args.no_send else f'sending to {args.dest}'}")
    if args.bench:
        print(f"bench: show your RIGHT arm and hand; once the overlay says TRACKING and you are still, "
              f"press s and hold for {args.still:.0f} s")

    window = not args.no_window
    arm_mode = args.backend == "arm"
    recorder = None
    brain_mode = args.backend == "brain"
    table, hand_since = None, None
    placed, quit_until = False, 0.0
    if brain_mode:
        from teleop_core.brain import TableMap
        from teleop_core.config import load_config

        from . import brain_view
        table = TableMap(load_config().brain)
    if arm_mode or brain_mode:
        from . import arm_view
        if args.calibrate:
            ap.error("--calibrate is for the other modes: use --backend posehand-full")
    calib = None
    if args.calibrate:
        from .calibration import CalibrationFlow
        calib = CalibrationFlow(args.user, Path(__file__).resolve().parents[2] / "data" / "calibration")
        window = True
        print(f"calibration for '{args.user}': follow the instructions at the bottom of the window")
    rows: list[dict] = []
    hold = paused = False
    events: list[list] = []  # [name, n, frames left]
    event_n = 0
    fps = 0.0
    n_fps, t_fps = 0, time.perf_counter()
    t_start = time.perf_counter()
    still_start = None
    code = 0
    try:
        while True:
            res = backend.get(timeout=3.0)
            if res is None:
                print("hand_tracker: no camera frames / results for 3 s")
                code = 2
                break
            fr, lm, t_start_ns, t_lm_ns = res.frame, res.landmarks, res.t_start_ns, res.t_landmarks_ns
            f = brain_hand(lm, table.c) if brain_mode else arm_copy(lm) if arm_mode else hand_only(lm) if args.backend == "hand" else feats(lm)
            if brain_mode and f.valid:
                hand = (f.reach[1], f.reach[2])
                if hand_since is not False:          # first 0.7 s of the hand: put the table there
                    hand_since = hand_since or time.perf_counter()
                    if time.perf_counter() - hand_since > 0.7:
                        table.recentre(hand, lm.image_aspect)
                        hand_since = False
                if hand_since is False:
                    x, y = table.to_robot(hand)
                    f.arm.update(x=round(float(x), 5), y=round(float(y), 5))
            t_feat_ns = time.time_ns()

            if calib is not None:
                calib.update(f)
                if calib.done and calib.path is not None and not getattr(calib, "_printed", False):
                    calib._printed = True
                    print(f"calibration saved: {calib.path}")
                elif calib.done and calib.error and not getattr(calib, "_printed", False):
                    calib._printed = True
                    print(f"calibration failed: {calib.error}")
                    code = 1
            keys = (["hold"] if hold or calib is not None else []) + [f"{e[0]}:{e[1]}" for e in events]
            frame = HandFrame(
                arm_id=args.arm_id, frame_id=fr.frame_id, t_capture_ns=fr.t_capture_ns,
                t_landmarks_ns=t_lm_ns, t_send_ns=0, valid=bool(f.pos_valid),
                hand_ok=bool(f.hand_ok),
                pose_conf=round(f.pose_conf, 3), hand_conf=round(f.hand_conf, 3),
                reach=[round(float(x), 5) if math.isfinite(x) else 0.0 for x in f.reach],
                pitch=round(f.pitch, 5) if f.hand_ok else 0.0,
                pinch=round(f.pinch, 5) if f.hand_ok else 0.0,
                arm=f.arm, keys=keys, raw={"L": round(f.arm_length, 4) if math.isfinite(f.arm_length) else 0.0})
            if not paused:
                sender.send(frame)
            for e in events:
                e[2] -= 1
            events = [e for e in events if e[2] > 0]

            ms_total = (t_feat_ns - fr.t_capture_ns) / 1e6
            n_fps += 1
            dt = time.perf_counter() - t_fps
            if dt >= 1.0:
                fps, n_fps, t_fps = n_fps / dt, 0, time.perf_counter()
            if args.bench:
                rows.append({"t": time.perf_counter(), "valid": f.valid, "reason": f.reason,
                             "worker": res.worker, "reach": f.reach.tolist(),
                             "pitch": f.pitch, "pinch": f.pinch, "fore": f.raw.get("fore", math.nan),
                             "ms_wait": (t_start_ns - fr.t_capture_ns) / 1e6,
                             "ms_model": (t_lm_ns - t_start_ns) / 1e6,
                             "ms_feat": (t_feat_ns - t_lm_ns) / 1e6, "ms_total": ms_total})
            if window:
                status = {"fps": fps, "cam_fps": cam.read_fps, "ms_model": (t_lm_ns - t_start_ns) / 1e6,
                          "ms_total": ms_total, "sent": sender.sent, "hold": hold, "paused": paused,
                          "mode": _bench_mode(args, rows, still_start), "hand_mode": args.backend == "hand"}
                robot_age = time.monotonic() - sender.status_t if sender.status else 1e9
                if arm_mode or brain_mode:
                    if recorder is None and not args.no_record and robot_age < 1.0:   # robot is live
                        recorder = arm_view.Recorder(Path(__file__).resolve().parents[2] / "data" / "recordings")
                        print(f"hand_tracker: recording to {recorder.dir}")
                    status["rec"] = recorder is not None
                    view = (brain_view.draw(fr.image, lm, f, status, sender.status, robot_age, table) if brain_mode
                            else arm_view.draw(fr.image, lm, f, status, sender.status, robot_age))
                    if recorder is not None:
                        recorder.add(view, fr.t_capture_ns, f.arm, sender.status if robot_age < 1.0 else None)
                else:
                    view = overlay.draw(fr.image, lm, f, status, res.crop, robot=sender.status, robot_age=robot_age,
                                        calib=calib.text() if calib is not None else None)
                if not placed:
                    placed = True
                    rects = win.place(view.shape[1], view.shape[0])
                    print(f"hand_tracker: window {rects}", flush=True)
                if time.perf_counter() < quit_until:
                    cv2.putText(view, "press Q again to stop the tries", (150, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                cv2.imshow(win.NAME, view)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    st = sender.status if sender is not None else None
                    busy = st is not None and st.trial_label and not st.trial_label.startswith("DONE")
                    if not busy or time.perf_counter() < quit_until:
                        break
                    quit_until = time.perf_counter() + 3.0      # a slip must not end a set of tries
                if k == ord(" "):
                    hold = not hold
                if k == ord("c") and brain_mode and f.valid:
                    table.recentre((f.reach[1], f.reach[2]), lm.image_aspect)
                if k == ord("p"):
                    paused = not paused
                if k == ord("h"):
                    event_n += 1
                    events.append(["home", event_n, 10])
                if k == ord("g"):
                    event_n += 1
                    events.append(["assist", event_n, 10])
                if k == ord("r"):
                    event_n += 1
                    events.append(["reset", event_n, 10])
                if k in (ord("s"), ord("S")) and args.bench and still_start is None:
                    still_start = time.perf_counter()
            if args.bench and len(rows) >= args.bench and (
                    still_start is None or time.perf_counter() >= still_start + args.still):
                break
    except KeyboardInterrupt:
        pass
    finally:
        wall = time.perf_counter() - t_start
        cam_fps = cam.read_fps
        if recorder is not None:
            recorder.close()
        cam.close()
        sender.close()
        backend.close()
        if window:
            cv2.destroyAllWindows()
    if args.bench and rows:
        _save_bench(rows, backend.name.replace(" ", ""))
        return 0 if bench_report(rows, wall, cam_fps, args.settle, args.still, still_start) else 1
    return code


if __name__ == "__main__":
    sys.exit(main())
