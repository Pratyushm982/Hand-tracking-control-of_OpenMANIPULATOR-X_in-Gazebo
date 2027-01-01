"""Smoothing filters driven by sample timestamps (seconds), not by call rate.

OneEuroFilter: Casiez, Roussel, Vogel, "1 Euro Filter", CHI 2012 (https://gery.casiez.net/1euro/).
A low-pass filter whose cutoff rises with speed: heavy smoothing when the hand is still (no
jitter), light smoothing when it moves fast (little lag). Tuning: set beta = 0, lower mincutoff
until jitter at rest is acceptable, then raise beta until fast motions stop lagging.

MedianWindow: per-component median of the last n samples (removes single-frame outliers, the
forward/depth axis has them; adds about (n-1)/2 frames of delay).
Deadband: "backlash" on a vector: the output only moves once the input is more than `width`
away, then follows at exactly that distance. A still hand gives a still target; the cost is
an offset of at most `width` (D37).
ConstantVelocityKalman: per-axis [position, velocity] Kalman filter, for the offline comparison.
"""

from __future__ import annotations

import math

import numpy as np


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """Scalar One Euro filter."""

    def __init__(self, mincutoff: float = 1.0, beta: float = 0.0, dcutoff: float = 1.0):
        self.mincutoff, self.beta, self.dcutoff = mincutoff, beta, dcutoff
        self.reset()

    def reset(self) -> None:
        self._x: float | None = None
        self._dx = 0.0
        self._t: float | None = None

    @property
    def value(self) -> float | None:
        return self._x

    def __call__(self, x: float, t: float) -> float:
        x = float(x)
        if self._x is None or self._t is None:
            self._x, self._t, self._dx = x, t, 0.0
            return x
        dt = t - self._t
        if dt <= 0:            # repeated or out-of-order timestamp: keep the current estimate
            return self._x
        dx = (x - self._x) / dt
        self._dx += _alpha(self.dcutoff, dt) * (dx - self._dx)
        cutoff = self.mincutoff + self.beta * abs(self._dx)
        self._x += _alpha(cutoff, dt) * (x - self._x)
        self._t = t
        return self._x


class OneEuroVector:
    """Independent One Euro filters per component of a vector (e.g. target xyz)."""

    def __init__(self, n: int, mincutoff: float = 1.0, beta: float = 0.0, dcutoff: float = 1.0):
        self._f = [OneEuroFilter(mincutoff, beta, dcutoff) for _ in range(n)]

    def reset(self) -> None:
        for f in self._f:
            f.reset()

    def __call__(self, x, t: float) -> np.ndarray:
        return np.array([f(v, t) for f, v in zip(self._f, x)])


class MedianWindow:
    def __init__(self, n: int = 1):
        self.n = max(1, int(n))
        self._buf: list[np.ndarray] = []

    def reset(self) -> None:
        self._buf.clear()

    def __call__(self, x) -> np.ndarray:
        v = np.asarray(x, dtype=float)
        if self.n == 1:
            return v.copy()
        self._buf.append(v.copy())
        del self._buf[:-self.n]
        return np.median(np.asarray(self._buf), axis=0)


class Deadband:
    def __init__(self, width: float = 0.0):
        self.width = float(width)
        self._y: np.ndarray | None = None

    def reset(self) -> None:
        self._y = None

    def __call__(self, x) -> np.ndarray:
        v = np.asarray(x, dtype=float)
        if self._y is None or self.width <= 0:
            self._y = v.copy()
            return v.copy()
        e = v - self._y
        n = float(np.linalg.norm(e))
        if n > self.width:
            self._y = self._y + e * (1.0 - self.width / n)
        return self._y.copy()


class ConstantVelocityKalman:
    """Per-axis constant-velocity Kalman filter. q = acceleration noise density, r = measurement
    variance (both per axis, in m^2/s^3 and m^2)."""

    def __init__(self, n: int, q: float = 5.0, r: float = 1e-4):
        self.n, self.q, self.r = n, q, r
        self.reset()

    def reset(self) -> None:
        self._x: np.ndarray | None = None      # (n, 2): position, velocity
        self._P: np.ndarray | None = None      # (n, 2, 2)
        self._t: float | None = None

    def __call__(self, z, t: float) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        if self._x is None or self._t is None:
            self._x = np.stack([z, np.zeros(self.n)], axis=1)
            self._P = np.tile(np.diag([self.r, 1.0]), (self.n, 1, 1))
            self._t = t
            return z.copy()
        dt = t - self._t
        if dt <= 0:
            return self._x[:, 0].copy()
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = self.q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
        H = np.array([1.0, 0.0])
        for i in range(self.n):
            x = F @ self._x[i]
            P = F @ self._P[i] @ F.T + Q
            S = H @ P @ H + self.r
            K = P @ H / S
            x = x + K * (z[i] - H @ x)
            P = (np.eye(2) - np.outer(K, H)) @ P
            self._x[i], self._P[i] = x, P
        self._t = t
        return self._x[:, 0].copy()
