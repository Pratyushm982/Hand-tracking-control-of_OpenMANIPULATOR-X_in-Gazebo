"""Arm-copy mode (D44): joint angles of a right arm held out sideways, from image landmarks.

2D, in the image plane, in degrees (un-mirrored image: the person's right arm points to the left):
    shoulder  upper arm above horizontal        elbow  forearm relative to the upper arm
    wrist     palm relative to the forearm      lifting = positive
Also: pinch = thumb-index gap / palm width (bending the wrist changed the palm-length version from
0.9 to 2.5 with an open hand); left_x = left wrist from the left shoulder in shoulder widths, outwards
positive; left_open = left fingertips-to-wrist / palm (about 0.8 fist, 1.75 open).
"""

from __future__ import annotations

import math

import numpy as np

ANGLES = ("shoulder", "elbow", "wrist")
MIN_VIS = 0.5


def _wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _dir(a, b, aspect: float) -> float:
    """Direction a->b in degrees; 0 = straight out to the person's right, 90 = up."""
    return math.degrees(math.atan2(-(b[1] - a[1]), -(b[0] - a[0]) * aspect))


def measure(pose, vis, right, left, right_world, aspect: float) -> dict:
    """Angles and other-hand signals from image landmarks; None where not visible."""
    out = dict.fromkeys((*ANGLES, "pinch", "left_x", "left_open", "upper_len", "fore_len"))
    if pose is None:
        return out
    q = np.array([aspect, 1.0])
    width = float(np.linalg.norm((pose[11] - pose[12]) * q)) or 1e-6
    if min(vis[12], vis[14], vis[16]) >= MIN_VIS:
        up, fore = _dir(pose[12], pose[14], aspect), _dir(pose[14], pose[16], aspect)
        out["shoulder"], out["elbow"] = up, _wrap(fore - up)
        out["upper_len"] = float(np.linalg.norm((pose[14] - pose[12]) * q)) / width
        out["fore_len"] = float(np.linalg.norm((pose[16] - pose[14]) * q)) / width
        if right is not None:
            out["wrist"] = _wrap(_dir(right[0], right[9], aspect) - fore)
    if right_world is not None:
        palm = float(np.linalg.norm(right_world[17] - right_world[5])) or 1e-6   # palm width: see D44
        out["pinch"] = float(np.linalg.norm(right_world[4] - right_world[8])) / palm
    if vis[15] >= MIN_VIS:
        out["left_x"] = float((pose[15][0] - pose[11][0]) * aspect / width)
    if left is not None:
        palm = float(np.linalg.norm((left[9] - left[0]) * q)) or 1e-6
        out["left_open"] = float(np.mean([np.linalg.norm((left[i] - left[0]) * q)
                                          for i in (8, 12, 16, 20)])) / palm
    return out
