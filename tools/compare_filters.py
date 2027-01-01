"""Smoothing compared on the hand positions recorded in the timed tries (Phase 8): none, One Euro, Kalman.

    python3 tools/compare_filters.py data/trials [--figures docs/figures] [--tag phase8_tries]

Every filter gets the same raw positions. Shake = how much the output moves (RMS, mm) around a slow
trend while the hand is still; lag = how late it is (ms) while the hand moves. Reference for both: the
same signal smoothed afterwards without delay. Each filter is run at several strengths, because one
setting alone says little: less shake always costs more lag, and the better filter has the lower curve.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trial_report as R  # noqa: E402

from teleop_core.config import load_config  # noqa: E402
from teleop_core.filters import ConstantVelocityKalman, MedianWindow, OneEuroVector  # noqa: E402

STILL, MOVING = 0.012, 0.05        # m/s on the table


def series(files):
    """Gap-free stretches of raw hand points: [(t, xy)], resampled by nothing, as they came."""
    out = []
    for p in files:
        for d in R.load([p]):
            t, xy = [], []
            for k in d["ticks"]:
                h = k.get("hand") or {}
                if not (k["new"] and k["valid"] and "x" in h):
                    continue
                tc = k["t_wall_ns"] / 1e9 - k["age_ms"] / 1000
                if t and not 0 < tc - t[-1] < 0.15:
                    if len(t) > 60:
                        out.append((np.array(t), np.array(xy)))
                    t, xy = [], []
                t.append(tc)
                xy.append([h["x"], h["y"]])
            if len(t) > 60:
                out.append((np.array(t), np.array(xy)))
    return out


def score(make, S):
    shake, lag = [], []
    for t, x in S:
        f = make()
        y = np.array([f(v, a) for v, a in zip(x, t)])
        ref = R.smooth(x, 4)
        sp = np.linalg.norm(np.gradient(ref, t, axis=0), axis=1)
        warm = np.arange(len(t)) > 15
        # properly still: also for the 0.3 s (9 frames) before and after
        st = (np.convolve(sp >= STILL, np.ones(19), "same") == 0) & warm
        if st.sum() > 10:
            shake += list(np.sum((y - R.smooth(y, 10))[st] ** 2, axis=1))
        mv = sp > MOVING
        if mv.sum() > 20:
            vel = np.gradient(ref, t, axis=0)[mv]       # error along the movement / speed = time behind
            lag.append((float(np.sum((ref - y)[mv] * vel)), float(np.sum(vel ** 2))))
    return (1000 * np.sqrt(np.mean(shake)) if shake else np.nan,
            1000 * sum(a for a, _ in lag) / sum(b for _, b in lag) if lag else np.nan)


class Chain:
    def __init__(self, n, cut, beta, dcut):
        self.m, self.f = MedianWindow(n), OneEuroVector(2, cut, beta, dcut)

    def __call__(self, v, t):
        return self.f(self.m(v), t)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path")
    ap.add_argument("--tag", default="phase8_tries_a1")
    ap.add_argument("--figures", default="")
    a = ap.parse_args()
    S = series(sorted(Path(a.path).glob(f"{a.tag}*.jsonl")))
    if not S:
        print("no recorded hand positions yet")
        return 2
    c = load_config().filter
    res = np.concatenate([x - R.smooth(x, 4) for _, x in S])
    r = float(np.var(res))
    none = score(lambda: (lambda v, t: v), S)
    ours = score(lambda: Chain(c.median_n, c.pos_mincutoff, c.pos_beta, c.dcutoff), S)
    euro = [(k, *score(lambda: Chain(1, k, c.pos_beta, c.dcutoff), S)) for k in (0.3, 0.6, 1.0, 1.7, 3.0, 5.0)]
    kal = [(q, *score(lambda: ConstantVelocityKalman(2, q, r), S)) for q in (1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0)]
    print(f"{len(S)} stretches, {sum(len(t) for t, _ in S)} hand positions; Kalman measurement noise {1000 * r ** .5:.2f} mm (measured)")
    print(f"{'filter':<34}{'shake (mm)':>12}{'lag (ms)':>10}")
    print(f"{'none':<34}{none[0]:12.2f}{none[1]:10.0f}")
    print(f"{'used: median ' + str(c.median_n) + ' + One Euro':<34}{ours[0]:12.2f}{ours[1]:10.0f}")
    for k, s, l in euro:
        print(f"{'One Euro, cutoff ' + str(k) + ' Hz':<34}{s:12.2f}{l:10.0f}")
    for q, s, l in kal:
        print(f"{'Kalman, q ' + str(q):<34}{s:12.2f}{l:10.0f}")
    if a.figures:
        plt = R.style()
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        for P, col, n in ((euro, R.BLUE, "One Euro"), (kal, R.ORANGE, "Kalman")):
            ax.plot([p[2] for p in P], [p[1] for p in P], "-o", color=col, lw=2, ms=8, label=n + " (weak to strong)")
        ax.plot(*none[::-1], "s", color=R.INK2, ms=9, label="no filter")
        ax.plot(*ours[::-1], "D", color=R.AQUA, ms=10, label="used here")
        ax.set_ylim(bottom=0)
        ax.legend()
        ax.set(title="Less shake costs more lag", xlabel="lag while moving (ms)", ylabel="shake while still (mm)")
        Path(a.figures).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(a.figures) / "filters.png")
        print(f"wrote {Path(a.figures) / 'filters.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
