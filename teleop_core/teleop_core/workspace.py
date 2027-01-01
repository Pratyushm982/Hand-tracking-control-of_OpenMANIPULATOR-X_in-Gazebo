"""Reachable-region model: clip a target to the box/annulus the hand may command, then make
sure the IK can reach it, pulling it toward a safe centre if not."""

from __future__ import annotations

import math

import numpy as np

from . import kinematics as K
from .config import WorkspaceConfig


class Workspace:
    def __init__(self, cfg: WorkspaceConfig, centre=(0.20, 0.0, 0.12)):
        self.cfg = cfg
        self.centre = self.clip_box(np.asarray(centre, dtype=float))

    def clip_box(self, p) -> np.ndarray:
        c = self.cfg
        p = np.array(p, dtype=float)
        p[0] = min(max(p[0], c.x[0]), c.x[1])
        p[1] = min(max(p[1], c.y[0]), c.y[1])
        p[2] = min(max(p[2], c.z[0]), c.z[1])
        # Horizontal annulus around joint1.
        dx, dy = p[0] - K.BASE_X, p[1]
        r = math.hypot(dx, dy)
        if r < c.r_min:
            if r < 1e-9:
                dx, dy, r = 1.0, 0.0, 1.0
            p[0], p[1] = K.BASE_X + dx / r * c.r_min, dy / r * c.r_min
        elif r > c.r_max:
            p[0], p[1] = K.BASE_X + dx / r * c.r_max, dy / r * c.r_max
        return p

    def contains(self, p) -> bool:
        return bool(np.allclose(self.clip_box(p), p, atol=1e-9))

    def reachable_target(self, p, pitch: float, seed=None, iters: int = 12) -> tuple[np.ndarray, K.IKSolution, bool]:
        """Clip ``p`` to the box, then solve IK (pitch relaxed if needed). If still unreachable,
        bisect along the line from the centre to the target for the furthest reachable point.
        Returns (target used, IK solution, clipped?)."""
        q = self.clip_box(p)
        clipped = not np.allclose(q, p, atol=1e-9)
        sol = K.ik_auto_pitch(q, pitch, seed=seed)
        if sol.ok:
            return q, sol, clipped
        lo, hi = 0.0, 1.0      # fraction of the way from centre to q
        best = (self.centre, K.ik_auto_pitch(self.centre, pitch, seed=seed))
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            cand = self.centre + mid * (q - self.centre)
            s = K.ik_auto_pitch(cand, pitch, seed=seed)
            if s.ok:
                lo, best = mid, (cand, s)
            else:
                hi = mid
        return best[0], best[1], True
