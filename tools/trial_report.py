"""Numbers and figures from the timed tries in data/trials (Phase 8).

    python3 tools/analyze_session.py data/trials --summary [--figures docs/figures] [--tag phase8_tries]

Only tries that count are used (practice is listed but left out of the statistics). What is measured:
  success, time     from the "trial" lines teleop_node writes (teleop_core.trials)
  system delay      camera frame read -> on the robot computer -> used by the control loop
                    -> the simulated joints do what was commanded
  hand to robot     lag between the hand's and the gripper's movement (best match of their speeds), so
                    it includes the smoothing and the speed limit that are there on purpose
  tracking error    gripper position: wanted vs commanded, and commanded vs reached in Gazebo
  real-time factor  simulated seconds per real second
Not included: the camera's own exposure and driver delay before a frame can be read.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "teleop_core"))

from teleop_core import kinematics as K  # noqa: E402

SURFACE, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"      # dataviz reference palette, slots 1-3
BOWL, CUBE = (0.06, -0.17), (0.17, 0.06)


def load(files):
    """-> [{name, trials: [...], ticks: [...]}]; a cut-off last line of a stopped run is skipped."""
    out = []
    for p in files:
        d = {"name": p.name, "trials": [], "ticks": []}
        for line in open(p, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("type") == "trial":
                r["end"] = len(d["ticks"])
                d["trials"].append(r)
            elif r.get("type") == "tick":
                d["ticks"].append(r)
        if d["trials"]:
            true_times(d)
            out.append(d)
    return out


def true_times(d):
    """Try durations on the camera's clock (the capture time of the hand frames). The robot computer's
    clock, which timed the tries live, ran up to 5 % slow in WSL. Needs the ticks with valid frames."""
    F = [t for t in d["ticks"] if t.get("new") and t.get("valid") and t.get("offset_ms") is not None]
    if len(F) < 2:
        return
    T = np.array([t["t"] for t in F])
    C = np.array([t["t_wall_ns"] / 1e9 + (t["offset_ms"] - t["age_ms"]) / 1000 for t in F])
    prev = 0
    for r in d["trials"]:
        run = [t for t in d["ticks"][prev:r["end"]] if t.get("try_step") == "RUN"]
        prev = r["end"]
        if run:
            a = run[0]["t"]
            r["seconds_robot_clock"] = r["seconds"]
            r["seconds"] = float(np.interp(a + r["seconds"], T, C) - np.interp(a, T, C))


def running(d):
    """Ticks of each counted try, split per try."""
    groups, cur = [], []
    for i, t in enumerate(d["ticks"]):
        if t.get("try_step") == "RUN" and t.get("try_counted"):
            cur.append(t)
        elif cur:
            groups.append(cur)
            cur = []
    return groups + ([cur] if cur else [])


def smooth(x, sigma):
    """Gaussian smoothing without delay (only possible afterwards, so it serves as the reference)."""
    n = max(1, int(4 * sigma))
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma) ** 2)
    k /= k.sum()
    x = np.asarray(x, float)
    return np.stack([np.convolve(np.pad(c, n, mode="edge"), k, "valid") for c in x.T], axis=1)


def lag_s(a, b, dt, limit=1.5):
    """How long b moves after a: the shift where their velocities match best. None if unclear."""
    va, vb = np.diff(smooth(a, 3), axis=0), np.diff(smooth(b, 3), axis=0)
    best = (-1.0, 0)
    for k in range(0, min(int(limit / dt), len(va) - 20)):
        x, y = va[:len(va) - k].ravel(), vb[k:].ravel()
        n = np.linalg.norm(x) * np.linalg.norm(y)
        c = float(x @ y / n) if n > 1e-12 else 0.0
        if c > best[0]:
            best = (c, k)
    return best[1] * dt if best[0] > 0.5 else None


def col(ticks, key):
    """Column as an array with gaps filled by the previous value; None when it is never there."""
    rows, last = [], None
    for t in ticks:
        v = t.get(key)
        last = v if v is not None else last
        rows.append(last)
    first = next((r for r in rows if r is not None), None)
    return None if first is None else np.array([first if r is None else r for r in rows], float)


def clocks_agree(d, drift_ms=1.0, around_s=3.0):
    """Marks each tick: did the clock difference stay put (within drift_ms) for around_s either side?"""
    T = np.array([t["t"] for t in d["ticks"]])
    O = np.array([t["offset_ms"] for t in d["ticks"]], float)
    a, b = np.searchsorted(T, T - around_s), np.searchsorted(T, T + around_s)
    for i, t in enumerate(d["ticks"]):
        t["clock_ok"] = bool(np.ptp(O[a[i]:b[i]]) < drift_ms)


def raw_hand(ticks):
    return col([{"h": [t["hand"]["x"], t["hand"]["y"]] if "x" in (t.get("hand") or {}) else None} for t in ticks], "h")


def collect(data):
    m = {"arrive": [], "wait": [], "sim": [], "system": [], "follow": [], "want": [], "reach": [], "rtf": [], "fps": []}
    m["clock"] = []
    for d in data:
        clocks_agree(d)
        for g in running(d):
            if len(g) < 100:
                continue
            T = np.array([t["t"] for t in g])
            dt = float(np.median(np.diff(T)))
            every = [t for t in g if t["new"] and t["valid"]]
            new = [t for t in every if t["clock_ok"]]
            m["clock"] += [t["clock_ok"] for t in every]
            arrive = np.array([t["latency_ms"] for t in new])
            wait = np.array([t["age_ms"] for t in new]) - arrive
            m["arrive"] += list(arrive)
            m["wait"] += list(wait)
            m["fps"].append(len(every) / (T[-1] - T[0]))
            qc, qm, qt = col(g, "q_cmd"), col(g, "q_meas"), col(g, "q_target")
            s = lag_s(qc, qm, dt)
            if s is not None:
                m["sim"].append(s * 1000)
                m["system"] += list(arrive + wait + s * 1000)
            meas = col(g, "ee_meas")
            hand = raw_hand(g)
            free = np.array([t.get("do") in ("FREE", "CARRY") for t in g])
            a = 0
            for i in range(1, len(g) + 1):           # stretches where the robot follows the hand
                if i == len(g) or free[i] != free[a]:
                    if free[a] and i - a > 75 and hand is not None and np.ptp(hand[a:i], axis=0).max() > 0.05:
                        f = lag_s(hand[a:i], meas[a:i, :2], dt)
                        if f is not None:
                            m["follow"].append(f * 1000)
                    a = i
            cmd = col(g, "ee_cmd")
            want = np.array([K.fk(q)[0] for q in qt])
            m["want"] += list(np.linalg.norm(want - cmd, axis=1) * 1000)
            m["reach"] += list(np.linalg.norm(cmd - meas, axis=1) * 1000)
            if "t_sim" in g[0]:
                m["rtf"].append((g[-1]["t_sim"] - g[0]["t_sim"]) / (T[-1] - T[0]))
    return m


def mp(x):
    return f"median {np.median(x):6.1f}   95 % below {np.percentile(x, 95):6.1f}" if len(x) else "no data"


def wilson(k, n, z=1.96):
    p = k / n
    c, w = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - w) / (1 + z * z / n), (c + w) / (1 + z * z / n)


def report(files, figures=None) -> int:
    data = load(files)
    if not data:
        print("no finished tries in these logs yet")
        return 2
    tries = [t for d in data for t in d["trials"]]
    print("logs: " + ", ".join(d["name"] for d in data))
    print(f"practice tries left out: {sum(not t['counted'] for t in tries)}")
    counted = [t for t in tries if t["counted"]]
    for on in (True, False):
        R = [t for t in counted if bool(t.get("help", True)) == on]
        if not R:
            continue
        S = [t["seconds"] for t in R if t["success"]]
        lo, hi = wilson(len(S), len(R))
        print(f"\nROBOT HELP {'ON' if on else 'OFF'}: {len(S)} of {len(R)} succeeded ({100 * len(S) / len(R):.0f} %, "
              f"95 % interval {100 * lo:.0f}-{100 * hi:.0f} %)")
        if S:
            q = np.percentile(S, [25, 50, 75])
            print(f"  time of the successful ones: median {q[1]:.1f} s (middle half {q[0]:.1f}-{q[2]:.1f} s, "
                  f"fastest {min(S):.1f}, slowest {max(S):.1f})")
        for t in R:
            if not t["success"]:
                print(f"  miss: try {t['n']} after {t['seconds']:.0f} s ({t['why']})")
        run = best = 0
        for t in R:
            run = run + 1 if t["success"] and t["seconds"] <= 120 else 0
            best = max(best, run)
        print(f"  most in a row within 120 s: {best} (Phase 7 needs 3: {'PASS' if best >= 3 else 'not yet'})")
    on = [d for d in data if any(t.get("help", True) for t in d["trials"])]
    m = collect(on or data)          # delay and accuracy: the sessions with the help on
    if not m["reach"]:
        print("\nno counted try is long enough to measure delay and accuracy")
        return 1
    print(f"\nDELAY (ms), from the {len(m['arrive'])} of {len(m['clock'])} hand frames where both clocks agreed")
    print("  camera frame read -> robot computer    " + mp(m["arrive"]))
    print("  waiting for the next control step      " + mp(m["wait"]))
    print("  command -> simulated joints            " + mp(m["sim"]))
    print("  = system delay                         " + mp(m["system"]))
    print("  hand moves -> gripper moves (with smoothing and speed limit)  " + mp(m["follow"]))
    print("ACCURACY of the gripper position (mm)")
    for k, n in (("want", "wanted vs commanded"), ("reach", "commanded vs reached")):
        v = np.array(m[k])
        print(f"  {n:<22} RMS {np.sqrt(np.mean(v ** 2)):5.1f}   {mp(v)}   max {v.max():.1f}")
    rtf = f"{np.median(m['rtf']):.2f}" if m["rtf"] else "not logged"
    print(f"hand frames used: {np.median(m['fps']):.1f} per second; simulation speed: {rtf} x real time")
    if len(m["arrive"]) and min(m["arrive"]) < 0:
        print("WARNING: negative delays: the two clocks were out of step, do not use the delay numbers")
    if figures:
        draw(on or data, counted, m, Path(figures))
    return 0


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "font.size": 11,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "axes.titlelocation": "left", "axes.titlesize": 13, "axes.titleweight": "bold",
        "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight"})
    return plt


def draw(data, counted, m, out: Path) -> None:
    plt = style()
    out.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.savefig(out / name)
        plt.close(fig)
        print(f"wrote {out / name}")

    R = [t for t in counted if t.get("help", True)] or counted
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for i, t in enumerate(R):
        if t["success"]:
            ax.bar(i, t["seconds"], width=0.55, color=BLUE)
            ax.text(i, 0.03 * max(x["seconds"] for x in R), f"{t['seconds']:.0f}", ha="center", va="bottom", color="white", weight="bold")
        else:
            ax.text(i, 0, "miss", ha="center", va="bottom", color=INK)
    S = [t["seconds"] for t in R if t["success"]]
    if S:
        ax.axhline(np.median(S), color=INK2, lw=1.2, ls=(0, (4, 3)))
        ax.text(len(R) - 0.45, np.median(S), f" median\n {np.median(S):.1f} s", va="center", color=INK2)
    ax.set(title=f"Time to put the red cube in the bowl: {len(S)} of {len(R)} succeeded", xlabel="try", ylabel="seconds")
    ax.set_xticks(range(len(R)), [str(i + 1) for i in range(len(R))])
    ax.grid(axis="x", visible=False)
    save(fig, "task_time.png")

    names = ["camera to robot computer", "wait for control step", "command to joints", "system delay", "hand to gripper (with\nsmoothing, speed limit)"]
    V = [m["arrive"], m["wait"], m["sim"], m["system"], m["follow"]]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for i, v in enumerate(V):
        if not len(v):
            continue
        a, b = np.median(v), np.percentile(v, 95)
        ax.plot([a, b], [i, i], color=BLUE, lw=2, alpha=0.45, solid_capstyle="round")
        ax.plot(a, i, "o", color=BLUE, ms=9)
        ax.text(b, i, f"  {a:.0f} ms", va="center", color=INK)
    ax.set_yticks(range(5), names)
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.margins(x=0.15)
    ax.grid(axis="y", visible=False)
    ax.set(title="Where the delay comes from", xlabel="milliseconds (dot = median, line reaches to the 95th percentile)")
    save(fig, "latency.png")

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    hi = max(np.percentile(m["want"], 99), np.percentile(m["reach"], 99))
    for k, c, n in (("want", ORANGE, "wanted vs commanded"), ("reach", BLUE, "commanded vs reached")):
        v = np.sort(m[k])
        ax.plot(v, np.linspace(0, 100, len(v)), color=c, lw=2, label=n)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, 101)
    ax.legend(loc="lower right")
    ax.set(title="How closely the gripper follows", xlabel="position error (mm)", ylabel="share of the time below (%)")
    save(fig, "tracking_error.png")

    g = [x for d in data for x in running(d) if len(x) >= 100]
    ok = sorted((x for x in g if x[-1].get("trial_s")), key=lambda x: abs(len(x) - np.median([len(y) for y in g])))
    x = ok[0] if ok else g[0]
    hand, ee = raw_hand(x), col(x, "ee_meas")
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    if hand is not None:
        ax.plot(-hand[:, 1] * 100, hand[:, 0] * 100, color=ORANGE, lw=1.5, label="where the hand pointed")
    ax.plot(-ee[:, 1] * 100, ee[:, 0] * 100, color=BLUE, lw=2, label="where the gripper went")
    for (px, py), n in ((CUBE, "red cube"), (BOWL, "bowl")):
        ax.plot(-py * 100, px * 100, "s" if n != "bowl" else "o", ms=13, mfc="none", mec=INK, mew=1.5)
        ax.annotate(n, (-py * 100, px * 100), xytext=(11, 9), textcoords="offset points", color=INK)
    ax.set_aspect("equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.set(title="One typical try, seen from above", xlabel="left / right (cm)", ylabel="away from the robot (cm)")
    save(fig, "path.png")
