"""Thumb-index pinch -> gripper position.

closure = (open_ratio - ratio) / (open_ratio - closed_ratio), clipped to [0, 1]
(0 = fingers open, 1 = pinched). The gripper opening follows the closure continuously, but a
firm pinch (closure >= snap_on) snaps it fully shut and keeps it shut until the closure drops
below snap_off. The gap between the two thresholds (hysteresis) stops a held object from being
dropped by tracking noise around one threshold.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import GripperConfig


@dataclass
class GripperCommand:
    position: float   # gripper_left_joint target (m)
    closure: float    # 0 open .. 1 pinched (after clipping)
    snapped: bool     # True while latched fully closed


class PinchGripper:
    def __init__(self, cfg: GripperConfig):
        self.cfg = cfg
        self.snapped = False

    def set_ratios(self, open_ratio: float, closed_ratio: float) -> None:
        """Calibration: measured ratios for this user's open hand and firm pinch."""
        if not open_ratio > closed_ratio > 0:
            raise ValueError("open_ratio must be > closed_ratio > 0")
        self.cfg.open_ratio, self.cfg.closed_ratio = float(open_ratio), float(closed_ratio)

    def closure(self, ratio: float) -> float:
        c = (self.cfg.open_ratio - ratio) / (self.cfg.open_ratio - self.cfg.closed_ratio)
        return float(min(max(c, 0.0), 1.0))

    def __call__(self, ratio: float) -> GripperCommand:
        c = self.closure(ratio)
        if self.snapped and c < self.cfg.snap_off:
            self.snapped = False
        elif not self.snapped and c >= self.cfg.snap_on:
            self.snapped = True
        g = self.cfg
        pos = g.pos_closed if self.snapped else g.pos_open + c * (g.pos_closed - g.pos_open)
        return GripperCommand(float(pos), c, self.snapped)
