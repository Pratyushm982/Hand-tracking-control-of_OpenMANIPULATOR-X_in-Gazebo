"""Webcam-only test: how steadily can the camera read each joint angle of an arm held out sideways?

No robot, no ROS. Walks the user through timed steps, then prints a table per step. Saves to
data/arm_test/<time>/ (git-ignored): video.mp4 (what the camera saw, mirrored, with the skeleton)
and frames.jsonl (landmarks and angles, one line per video frame).

    .venv-win\\Scripts\\python tools\\arm_copy_test.py               # guided run, q = quit
    .venv-win\\Scripts\\python tools\\arm_copy_test.py --analyze data\\arm_test\\<time>
    .venv-win\\Scripts\\python tools\\arm_copy_test.py --probe 60    # speed only, saves nothing

Angles are 2D, in the image plane, in degrees (the person's right arm points to the image left):
    shoulder  upper arm above horizontal          elbow  forearm relative to the upper arm
    wrist     palm relative to the forearm        up/anticlockwise as the arm lifts = positive
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tracker"), str(ROOT / "teleop_core")]

from hand_tracker.arm_angles import ANGLES, measure  # noqa: E402

GAP_S = 8.0  # reading time before each step
STEPS = [  # key, seconds, instruction (short: it is read from 1.5 m away)
    ("still_1", 10, "RIGHT arm out, bent a little. HOLD STILL"),
    ("shoulder", 14, "RIGHT arm: whole arm UP and DOWN, slowly"),
    ("elbow", 14, "RIGHT ELBOW only: bend and straighten"),
    ("wrist", 14, "RIGHT WRIST only: bend up and down"),
    ("pinch", 14, "RIGHT hand: PINCH and open. Arm still"),
    ("left_move", 14, "LEFT hand: side to side. RIGHT arm still"),
    ("left_fist", 14, "LEFT hand: FIST and open. RIGHT arm still"),
    ("still_2", 10, "RIGHT elbow bent 90 degrees. HOLD STILL"),
]


def make_backend():
    from hand_tracker.landmarks import ArmBackend
    return ArmBackend().raw()


# ---------------------------------------------------------------- analysis

def smooth(t, x):
    """The live filter chain: median of 5, then One Euro."""
    from teleop_core.filters import MedianWindow, OneEuroFilter
    med, one = MedianWindow(5), OneEuroFilter(mincutoff=0.5, beta=0.02)
    return np.array([one(float(med([v])[0]), s) for s, v in zip(t, x)])


def analyze(folder: Path) -> None:
    rows = [json.loads(line) for line in open(folder / "frames.jsonl", encoding="utf-8")]
    t = np.array([r["t"] for r in rows])
    print(f"{folder}\n{len(rows)} frames, {len(rows) / max(1e-6, t[-1] - t[0]):.1f} FPS, "
          f"camera->angles median {np.median([r['latency_ms'] for r in rows]):.0f} ms")
    print("Per step: seen = share of frames; range = 5-95 % spread; after the filter in brackets.")
    for key, _, _ in STEPS:
        R = [r for r in rows if r["step"] == key]
        if not R:
            print(f"{key:10s} not recorded")
            continue
        parts = []
        for a in (*ANGLES, "pinch", "left_x", "left_open"):
            v = [(r["t"], r["m"][a]) for r in R if r["m"][a] is not None]
            if len(v) < 10:
                parts.append(f"{a} seen {len(v) / len(R):.0%}")
                continue
            tt, x = np.array(v).T
            if a in ANGLES:
                x = np.degrees(np.unwrap(np.radians(x)))
            s = smooth(tt, x)[min(15, len(x) // 3):]  # drop the filter's start-up
            spread = lambda y: float(np.subtract(*np.percentile(y, [95, 5])))
            n = 1 if a in ANGLES else 2
            parts.append(f"{a} seen {len(v) / len(R):.0%} mid {np.median(x):.{n}f} "
                         f"range {spread(x):.{n}f} ({spread(s):.{n}f})")
        print(f"{key:10s} " + "\n           ".join(parts))


# ---------------------------------------------------------------- guided run

def _draw(img, d, m, title, line, bar):
    import cv2
    h, w = img.shape[:2]
    pt = lambda p: (int(p[0] * w), int(p[1] * h))
    if d["pose"] is not None:
        for a, b, c in ((12, 14, (0, 200, 255)), (14, 16, (0, 255, 0)), (11, 13, (160, 160, 160)), (13, 15, (160, 160, 160))):
            cv2.line(img, pt(d["pose"][a]), pt(d["pose"][b]), c, 3)
    for s, c in (("right", (255, 120, 0)), ("left", (200, 0, 200))):
        if d[s] is not None:
            for p in d[s]:
                cv2.circle(img, pt(p), 2, c, -1)
    img = cv2.flip(img, 1)
    go = title.startswith("DO IT")
    cv2.rectangle(img, (0, 0), (w, 92), (0, 90, 0) if go else (0, 0, 0), -1)
    cv2.putText(img, title, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(img, line, (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (0, 255, 255), 3)
    cv2.rectangle(img, (0, 92), (int(w * bar), 102), (0, 255, 0), -1)
    txt = "  ".join(f"{a} {m[a]:.0f}" if m[a] is not None else f"{a} --" for a in ANGLES)
    cv2.putText(img, txt, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return img


def _beep(hz: int) -> None:
    """High = start moving, low = stop and read. In a thread, so frames keep flowing."""
    import threading
    try:
        import winsound
    except ImportError:
        return
    threading.Thread(target=winsound.Beep, args=(hz, 250), daemon=True).start()


def run(probe: int = 0) -> int:
    import cv2
    from hand_tracker.camera import Camera
    from hand_tracker.pipeline import Pipeline

    cam = Camera(0, 1280, 720)
    pipe = Pipeline(make_backend, cam, workers=2)
    folder = video = log = None
    if not probe:
        folder = ROOT / "data" / "arm_test" / time.strftime("%Y%m%d_%H%M%S")
        folder.mkdir(parents=True)
        video = cv2.VideoWriter(str(folder / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (960, 540))
        log = open(folder / "frames.jsonl", "x", encoding="utf-8")
        cv2.namedWindow("arm test")
        cv2.setWindowProperty("arm test", cv2.WND_PROP_TOPMOST, 1)
    n, t0, ready, start, lat = 0, time.perf_counter(), None, None, []
    code, last_step = 0, "wait"
    try:
        while True:
            res = pipe.get(timeout=5.0)
            if res is None:
                print("no camera frames for 5 s")
                code = 2
                break
            d = res.landmarks
            m = measure(d["pose"], d["vis"], d["right"], d["left"], d["right_world"], d["aspect"])
            now = time.perf_counter()
            lat.append((time.time_ns() - res.frame.t_capture_ns) / 1e6)
            n += 1
            if probe:
                if n >= probe:
                    print(f"{n / (now - t0):.1f} FPS, camera->angles median {np.median(lat):.0f} ms")
                    break
                continue
            step = "wait"
            if start is None:
                missing = [w for w, k in (("right arm", "elbow"), ("right hand", "wrist"),
                                          ("left arm", "left_x"), ("left hand", "left_open")) if m[k] is None]
                ready = (ready or now) if not missing else None
                title = "Sit back: BOTH arms and hands in view"
                line, bar = ("Not seen: " + ", ".join(missing), 0.0) if missing else ("Good, starting...", min(1, (now - ready) / 2))
                if ready and now - ready > 2:
                    start = now
            else:
                e = now - start
                for i, (key, dur, text) in enumerate(STEPS):
                    if e < GAP_S:
                        title, line, bar = f"READ {i + 1}/{len(STEPS)}: starts in {math.ceil(GAP_S - e)}", text, 0.0
                        break
                    e -= GAP_S
                    if e < dur:
                        step, title, line, bar = key, f"DO IT NOW {i + 1}/{len(STEPS)}: {math.ceil(dur - e)} s left", text, e / dur
                        break
                    e -= dur
                else:
                    print("finished all steps")
                    break
            if step != last_step:
                _beep(1000 if step != "wait" else 500)
                last_step = step
            small = cv2.resize(res.frame.image, (960, 540), interpolation=cv2.INTER_AREA)
            img = _draw(small, d, m, title, line, bar)
            video.write(img)
            lst = lambda a: None if a is None else np.round(a, 5).tolist()
            log.write(json.dumps({"t": res.frame.t_capture_ns / 1e9, "step": step, "latency_ms": round(lat[-1], 1),
                                  "worker": res.worker, "m": m, "aspect": d["aspect"],
                                  **{k: lst(d[k]) for k in ("pose", "vis", "right", "left", "right_world")}}) + "\n")
            cv2.imshow("arm test", img)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                print("stopped by user")
                break
    finally:
        pipe.close()
        cam.close()
        if video is not None:
            video.release()
            log.close()
            cv2.destroyAllWindows()
    if folder and n > 10:
        analyze(folder)
    return code


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--analyze", type=Path)
    ap.add_argument("--probe", type=int, default=0)
    a = ap.parse_args()
    sys.exit(analyze(a.analyze) if a.analyze else run(a.probe))
