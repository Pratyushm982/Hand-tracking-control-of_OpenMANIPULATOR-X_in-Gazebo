"""Per-user calibration: captured poses -> mapping and gripper settings (Phase 7).

The tracker captures the median features over a short hold for each pose in POSES. `derive`
turns them into config values so that the user's comfortable range covers the table area with
the cubes and the bowl:

    neutral (relaxed, hand in front)   -> robot CENTRE (over the table, carry height)
    far     (arm stretched forward)    -> x = FAR_X        (gain, x; mirrored below neutral)
    left / right                       -> y = LEFT_Y / RIGHT_Y   (one straight line through
                                          both; neutral's y follows from it, it is not forced
                                          to 0, so a short reach on one side can't blow up
                                          the gain on that side)
    low     (hand down to the table)   -> z = LOW_Z        (gain_neg, z; same gain above)
    flat / down                        -> hand_pitch_flat / hand_pitch_down
    open / pinch                       -> gripper open_ratio / closed_ratio

Pure Python: the tracker (Windows) writes the JSON, teleop_node (WSL) applies it.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

# "flat"/"down" (hand tilt, copy mode only) are optional and no longer captured (D42)
POSES = ("neutral", "far", "left", "right", "low", "open", "pinch")

# Robot targets (m, arm base frame) for the calibration poses. Cubes sit at x 0.10-0.19,
# y -0.04..0.15, the bowl at (0.06, -0.17); a cube is grasped at z ~0.028 (Phase 4).
CENTRE = (0.13, 0.0, 0.08)
FAR_X = 0.23
LEFT_Y = 0.19
RIGHT_Y = -0.21
LOW_Z = 0.02
MIN_SPAN = 0.08        # normalised reach a pose must differ from neutral by
MIN_PINCH_GAP = 0.15   # open ratio - pinch ratio


class CalibrationError(ValueError):
    pass


def _gain(target: float, centre: float, reach: float, neutral: float, what: str) -> float:
    d = reach - neutral
    if abs(d) < MIN_SPAN:
        raise CalibrationError(f"'{what}' is too close to neutral ({d:+.2f}); move further")
    g = (target - centre) / d
    if g <= 0:
        raise CalibrationError(f"'{what}' went the wrong way ({d:+.2f})")
    return g


def derive(c: dict) -> dict:
    """c: {pose: {"reach": [3], "pitch": rad, "pinch": ratio}} for every pose in POSES.
    Returns {"mapping": {...}, "gripper": {...}} with teleop.yaml key names."""
    missing = [p for p in POSES if p not in c]
    if missing:
        raise CalibrationError(f"missing poses {missing}")
    n = c["neutral"]["reach"]
    gx = _gain(FAR_X, CENTRE[0], c["far"]["reach"][0], n[0], "far")
    yl, yr = c["left"]["reach"][1], c["right"]["reach"][1]
    if yl - yr < 2 * MIN_SPAN:
        raise CalibrationError(f"left ({yl:+.2f}) and right ({yr:+.2f}) are too close; move further")
    gy = (LEFT_Y - RIGHT_Y) / (yl - yr)
    cy = RIGHT_Y + gy * (n[1] - yr)
    gz = _gain(LOW_Z, CENTRE[2], c["low"]["reach"][2], n[2], "low")
    tilt = {}
    if "flat" in c and "down" in c:
        flat, down = float(c["flat"]["pitch"]), float(c["down"]["pitch"])
        if down - flat < 0.3:
            raise CalibrationError(f"hand pitch down ({down:.2f}) not clearly below flat ({flat:.2f}) rad")
        tilt = {"hand_pitch_flat": round(flat, 4), "hand_pitch_down": round(down, 4)}
    o, p = float(c["open"]["pinch"]), float(c["pinch"]["pinch"])
    if o - p < MIN_PINCH_GAP:
        raise CalibrationError(f"pinch {p:.2f} vs open {o:.2f}: spread the fingers more / pinch tighter")
    # D41 table control: hand right..left -> robot right..left; hand low..high -> near..far.
    # The high end is not captured: it mirrors "low" about neutral (a comfortable raise).
    zl = float(c["low"]["reach"][2])
    if n[2] - zl < MIN_SPAN:
        raise CalibrationError(f"'low' is too close to neutral ({zl - n[2]:+.2f}); move further")
    return {
        "mapping": {"planar_person_y": [round(float(yr), 4), round(float(yl), 4)],
                    "planar_person_z": [round(zl, 4), round(float(n[2]) + (float(n[2]) - zl), 4)],
                    "neutral": [round(float(v), 4) for v in n],
                    "centre": [CENTRE[0], round(cy, 4), CENTRE[2]],
                    "gain": [round(gx, 4), round(gy, 4), round(gz, 4)],
                    "gain_neg": [round(gx, 4), round(gy, 4), round(gz, 4)],
                    **tilt},
        # pinch fully closed a little before the user's tightest pinch, open a little before
        # fully spread, so both ends are reachable without strain
        "gripper": {"open_ratio": round(o - 0.1 * (o - p), 4), "closed_ratio": round(p + 0.1 * (o - p), 4)},
    }


def rederive(path: str | Path) -> dict:
    """Recompute mapping/gripper from the captures stored in a calibration JSON (after a change
    to `derive`), keeping the captures; returns the new document."""
    doc = load(path)
    doc.update(derive(doc["captures"]))
    Path(path).write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return doc


def save(path: str | Path, user: str, captures: dict, derived: dict) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = {"user": user, "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
           "captures": captures, **derived}
    p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return p


def load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def apply(cfg, cal: dict) -> None:
    """Overwrite cfg.mapping / cfg.gripper fields with the calibration's values (in place)."""
    for section in ("mapping", "gripper"):
        target = getattr(cfg, section)
        for k, v in cal.get(section, {}).items():
            if not hasattr(target, k):
                raise CalibrationError(f"unknown {section} key {k!r} in calibration")
            setattr(target, k, v)
