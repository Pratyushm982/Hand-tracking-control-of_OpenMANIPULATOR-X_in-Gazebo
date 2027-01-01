"""Angle geometry of tools/arm_copy_test.py on a synthetic arm."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from arm_copy_test import measure  # noqa: E402

ASPECT = 16 / 9


def arm(shoulder, elbow, wrist):
    """Un-mirrored image: the person's right arm points to the image left, y is down."""
    pose, right = np.full((33, 2), 0.5), np.zeros((21, 2))
    pose[11], pose[12], pose[15] = (0.6, 0.5), (0.5, 0.5), (0.7, 0.5)
    step = lambda p, deg, r: p + np.array([-r * math.cos(math.radians(deg)) / ASPECT, -r * math.sin(math.radians(deg))])
    pose[14] = step(pose[12], shoulder, 0.2)
    pose[16] = step(pose[14], shoulder + elbow, 0.2)
    right[0] = pose[16]
    right[9] = step(right[0], shoulder + elbow + wrist, 0.08)
    return pose, right


@pytest.mark.parametrize("angles", [(0, 0, 0), (30, 40, -20), (-45, 90, 35), (60, 100, 45)])
def test_angles_are_recovered(angles):
    pose, right = arm(*angles)
    m = measure(pose, np.ones(33), right, None, None, ASPECT)
    assert [m["shoulder"], m["elbow"], m["wrist"]] == pytest.approx(angles, abs=1e-6)


def test_hidden_arm_gives_nothing():
    pose, right = arm(0, 0, 0)
    vis = np.ones(33)
    vis[14] = 0.1
    m = measure(pose, vis, right, None, None, ASPECT)
    assert m["shoulder"] is None and m["elbow"] is None and m["wrist"] is None
