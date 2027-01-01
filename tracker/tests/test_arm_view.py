"""The drawn robot must match the real kinematics, and the window must survive missing data."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from hand_tracker import arm_view
from hand_tracker.features import Landmarks, arm_copy
from teleop_core import kinematics as K
from teleop_core.protocol import Status


def test_side_view_tip_matches_fk():
    q = [0.4, 0.3, -0.5, 1.2]
    r, z = arm_view.side_points(q)[-1]
    p = K.fk(q)[0]
    assert (r, z) == pytest.approx((math.hypot(p[0] - K.BASE_X, p[1]), p[2]))


def test_window_and_recorder(tmp_path):
    img = np.zeros((720, 1280, 3), np.uint8)
    lm = Landmarks()
    f = arm_copy(lm)
    assert not f.valid
    st = dict(fps=20, ms_total=50, hold=False, rec=False)
    assert arm_view.draw(img, lm, f, st, None, 1e9).shape == (450, 1100, 3)
    robot = Status("a1", "TRACKING", [0.17, 0.06, 0.03], 0.0, cubes={"red_cube": [0.17, 0.06, 0.014]},
                   assist="ARM", hint="x", q=[0.36, 0.2, 0.0, 1.36])
    rec = arm_view.Recorder(tmp_path)
    for i in range(30):
        rec.add(arm_view.draw(img, lm, f, st, robot, 0.0), i * 40_000_000 + 1, {}, robot)
    rec.close()
    import cv2
    assert abs(cv2.VideoCapture(str(rec.dir / "run.mkv")).get(7) - 30) <= 1
