"""Brain mode (D46) against a tiny table simulation: a closed gripper on a cube carries it."""
import math

import numpy as np
import pytest

from teleop_core import kinematics as K
from teleop_core.brain import Brain, Do, TableMap, hand_closed, solve
from teleop_core.config import BrainConfig

DT = 0.02
C = BrainConfig()


class World:
    def __init__(self, grip_works=True):
        self.b = Brain(C, 0.019, C.pos_closed)
        self.cubes = {"red_cube": [0.17, 0.06, 0.014], "green_cube": [0.19, -0.04, 0.014], "blue_cube": [0.10, 0.15, 0.014]}
        self.works = grip_works
        self.stuck = None
        self.seen = []

    def run(self, s, pointer, closed):
        for _ in range(round(s / DT)):
            o = self.b.step(DT, pointer, closed, self.cubes)
            tip = np.array([K.BASE_X + o.p[0] * math.cos(o.p[1]), o.p[0] * math.sin(o.p[1]), o.p[2]])
            if o.gripper < 0 and self.stuck is None and self.works:
                self.stuck = next((n for n, v in self.cubes.items() if np.linalg.norm(np.array(v) - tip) < 0.02), None)
            if o.gripper > 0 and self.stuck:
                self.cubes[self.stuck][2] = 0.014
                self.stuck = None
            if self.stuck:
                self.cubes[self.stuck] = [*tip]
            if not self.seen or self.seen[-1] != o.do:
                self.seen.append(o.do)
        return o


def test_imprecise_hand_still_gets_the_cube_and_bowls_it():
    for name in ("red_cube", "green_cube", "blue_cube"):
        w = World()
        x, y, _ = w.cubes[name]
        o = w.run(3, (x - 0.02, y + 0.025), False)
        assert o.target == name
        o = w.run(5, (x - 0.02, y + 0.025), True)
        assert o.do == Do.CARRY and w.b.held == name
        o = w.run(5, (0.08, -0.15), True)
        assert o.target == "bowl"
        w.run(5, (0.08, -0.15), False)
        assert np.hypot(*(np.array(w.cubes[name][:2]) - C.bowl)) < 0.02 and w.b.held is None


def test_without_assist_the_same_hand_misses():
    w = World()
    w.b.assist = False
    w.run(3, (0.15, 0.085), False)
    o = w.run(6, (0.15, 0.085), True)
    assert o.do == Do.FREE and w.b.held is None and o.target == ""


def test_checks_its_grip_and_retries_once():
    w = World(grip_works=False)
    w.run(3, (0.17, 0.06), False)
    o = w.run(12, (0.17, 0.06), True)
    assert w.seen.count(Do.GRIP) == 2 and o.do == Do.FREE


def test_opening_early_cancels_but_a_flicker_does_not():
    w = World()
    w.run(3, (0.17, 0.06), False)
    w.run(0.4, (0.17, 0.06), True)
    assert w.run(0.1, (0.17, 0.06), False).do in (Do.ALIGN, Do.LOWER)
    w.run(0.2, (0.17, 0.06), True)
    w.run(1.5, (0.17, 0.06), False)
    assert w.b.do == Do.FREE and Do.GRIP not in w.seen


def test_closing_away_from_cubes_does_nothing():
    w = World()
    w.run(2, (0.10, -0.02), False)
    assert w.run(1, (0.10, -0.02), True).do == Do.FREE and "no cube" in w.b.hint()


def test_carried_cube_is_set_down_gently_elsewhere_and_lost_hand_changes_nothing():
    w = World()
    w.run(3, (0.17, 0.06), False)
    w.run(5, (0.17, 0.06), True)
    w.run(3, None, None)
    assert w.b.do == Do.CARRY
    w.run(3, (0.14, 0.0 + 0.0), True)
    w.run(5, (0.14, 0.02), False)
    assert w.b.do == Do.FREE and Do.DOWN in w.seen


def test_target_does_not_flicker_between_two_cubes():
    w = World()
    rng = np.random.default_rng(0)
    w.run(1, (0.18, 0.0), False)
    mid = np.array([0.18, 0.01])
    t = [w.run(DT, mid + rng.normal(0, 0.002, 2), False).target for _ in range(200)]
    assert sum(a != b for a, b in zip(t, t[1:])) <= 1


def test_every_hover_point_is_reachable_and_smooth():
    for th in (-1.3, 0.0, 1.3):
        q = None
        for r in np.arange(C.r[0], C.r[1] + 1e-9, 0.005):
            s = solve((r, th, C.hover_z), q)
            assert s.ok, r
            assert q is None or np.abs(s.q - q).max() < 0.25
            q = s.q
    for x, y in ((0.17, 0.06), (0.19, -0.04), (0.10, 0.15)):
        r, th = math.hypot(x - K.BASE_X, y), math.atan2(y, x - K.BASE_X)
        assert solve((r, th, C.grasp_z)).pitch == pytest.approx(K.PITCH_DOWN, abs=0.1)


def test_table_map_round_trip_and_hand_state():
    m = TableMap(C)
    m.recentre((0.5, -0.4), 16 / 9)
    assert m.to_robot(m.to_hand((0.17, 0.06))) == pytest.approx((0.17, 0.06))
    assert m.to_robot(m.centre + (0.1, 0))[1] > m.to_robot(m.centre)[1]     # person's left = robot's left
    assert hand_closed(0.8, 0.9, C) and hand_closed(1.6, 0.2, C)
    assert hand_closed(1.75, 1.2, C) is False and hand_closed(1.3, 0.9, C) is None


def test_three_cubes_get_three_spots_in_the_bowl():
    w = World()
    for name in ("green_cube", "red_cube", "blue_cube"):
        x, y, _ = w.cubes[name]
        w.run(3, (x, y), False)
        w.run(6, (x, y), True)
        w.run(5, (0.08, -0.15), True)
        w.run(6, (0.08, -0.15), False)
    P = [np.array(v[:2]) for v in w.cubes.values()]
    gaps = [np.linalg.norm(P[i] - P[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
    assert min(gaps) > 0.035 and all(np.linalg.norm(p - C.bowl) < 0.045 for p in P)
    for d in C.bowl_slots:
        assert solve((math.hypot(C.bowl[0] - K.BASE_X, C.bowl[1]) + d, -1.295, C.bowl_z)).ok


def test_table_stays_clear_of_the_text_in_the_window():
    m = TableMap(C)
    for hand in ((0, -0.5), (0, 0.5), (0.9, 0), (-0.9, 0)):
        m.recentre(hand, 16 / 9)
        assert m.centre[1] - C.box_half[1] >= -0.38 and m.centre[1] + C.box_half[1] <= 0.44
        assert abs(m.centre[0]) + C.box_half[0] <= 16 / 18
        assert m.to_hand(C.bowl)[1] > -0.33           # the whole bowl circle is visible
