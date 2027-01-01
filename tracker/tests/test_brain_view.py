"""Brain mode (D46): hand state from landmarks, and the window with and without data."""
import numpy as np

from hand_tracker import brain_view
from hand_tracker.features import Landmarks, brain_hand, hand_only
from teleop_core.brain import TableMap
from teleop_core.config import BrainConfig
from teleop_core.protocol import Status

C = BrainConfig()


def hand(tip: float) -> Landmarks:
    """Palm 0.09 m long, 0.07 wide; the four fingertips `tip` palms from the wrist."""
    w = np.zeros((21, 3))
    w[9], w[5], w[17] = (0, -0.09, 0), (0.035, -0.085, 0), (-0.035, -0.085, 0)
    for i, x in zip((8, 12, 16, 20), (0.03, 0.01, -0.01, -0.03)):
        w[i] = (x, -0.09 * tip, 0)
    w[4] = (0.10, -0.05, 0)
    img = w[:, :2] * 1.5 + (0.5, 0.5)
    return Landmarks(hand_img=img, hand_world=w, hand_score=0.9)


def test_open_hand_and_fist():
    f = brain_hand(hand(1.8), C)
    assert f.valid and f.hand_ok and f.arm["closed"] == 0.0
    assert brain_hand(hand(0.8), C).arm["closed"] == 1.0
    assert hand_only(hand(1.8)).hand_ok
    assert not brain_hand(Landmarks(), C).valid


def test_window():
    img = np.zeros((720, 1280, 3), np.uint8)
    st = dict(fps=20, ms_total=50, hold=False, rec=True)
    t = TableMap(C)
    lm = Landmarks()
    assert brain_view.draw(img, lm, brain_hand(lm, C), st, None, 1e9, t).shape == (450, 1100, 3)
    t.recentre((-0.6, 0.4), 16 / 9)
    r = Status("a1", "TRACKING", [0.17, 0.06, 0.1], 0.9, cubes={"red_cube": [0.17, 0.06, 0.014]}, target="red_cube",
               assist="FREE", hint="x", q=[0.3, 0.2, -0.5, 1.8])
    lm = hand(1.8)
    out = brain_view.draw(img, lm, brain_hand(lm, C), st, r, 0.0, t)
    assert (out[:396, :800] == (0, 255, 255)).all(axis=2).any()        # the target is marked
