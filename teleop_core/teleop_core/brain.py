"""Brain mode (D46): the person points with one hand, the robot does the precise part.

    hand over the table picture -> where the gripper hovers (two axes, no depth, no wrist)
    intent   which cube is meant: nearest to where the hand is heading, with hysteresis
    pull     near that cube the gripper leans onto it
    close    (fist or pinch) the robot lines up, lowers, grips, lifts, checks it really holds
             the cube, and tries once more if it does not
    open     over the bowl: lowers and lets go; elsewhere: sets the cube down on the table

Height, gripper angle and grasping are the robot's. With `assist` off there is no intent and no
pull: closing the hand grabs straight below the gripper (for comparing the two, Phase 8).
Shared autonomy after Javdani et al. 2018; fist / open palm as in arXiv 2508.14994. Pure Python.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from . import kinematics as K
from .config import BrainConfig


class Do(str, Enum):
    FREE = "FREE"
    ALIGN = "ALIGN"
    LOWER = "LOWER"
    GRIP = "GRIP"
    LIFT = "LIFT"
    CARRY = "CARRY"
    PLACE = "PLACE"        # over the release spot
    DOWN = "DOWN"
    RELEASE = "RELEASE"
    RISE = "RISE"


AUTO = (Do.ALIGN, Do.LOWER, Do.GRIP, Do.LIFT, Do.PLACE, Do.DOWN, Do.RELEASE, Do.RISE)


# ---------------------------------------------------------------- hand -> table
class TableMap:
    """Hand position in the webcam image (x to the person's left, y up, in image heights) <-> robot
    (x, y). Laid out like the table seen from behind the robot: hand up = further away."""

    def __init__(self, c: BrainConfig, centre=None):
        self.c = c
        self.centre = np.array(c.box_centre if centre is None else centre, float)

    def recentre(self, hand, aspect: float) -> None:
        """Put the table where the hand is, as far as it still fits in the picture."""
        hw, hh = self.c.box_half
        mx = max(0.0, aspect / 2 - hw - 0.03)
        # the window has a line of text at the top and a bar at the bottom: keep the table between them
        low, high = -0.5 + hh + 0.15, 0.5 - hh - 0.08
        self.centre = np.array([np.clip(hand[0], -mx, mx), np.clip(hand[1], low, high)])

    def to_robot(self, hand) -> np.ndarray:
        u = np.clip((np.asarray(hand, float) - self.centre) / self.c.box_half, -1, 1)
        x0, x1 = self.c.x
        y0, y1 = self.c.y
        return np.array([x0 + (u[1] + 1) / 2 * (x1 - x0), y0 + (u[0] + 1) / 2 * (y1 - y0)])

    def to_hand(self, xy) -> np.ndarray:
        x0, x1 = self.c.x
        y0, y1 = self.c.y
        u = np.array([2 * (xy[1] - y0) / (y1 - y0) - 1, 2 * (xy[0] - x0) / (x1 - x0) - 1])
        return self.centre + u * self.c.box_half


def hand_closed(openness: float, pinch: float, c: BrainConfig) -> bool | None:
    """Fist or pinch = closed, clearly open = open, in between = no opinion."""
    if openness < c.fist_on or pinch < c.pinch_on:
        return True
    if openness > c.open_on and pinch > c.pinch_off:
        return False
    return None


# ---------------------------------------------------------------- robot pose
def solve(p_polar, seed=None) -> K.IKSolution:
    """IK for (r, yaw, z): pointing straight down, leaning outwards only as far as reach needs."""
    r, th, z = p_polar
    xyz = (K.BASE_X + r * math.cos(th), r * math.sin(th), z)
    s = K.ik(xyz, K.PITCH_DOWN, seed=seed)
    if s.ok:
        return s
    good, bad = None, K.PITCH_DOWN
    for deg in range(88, -1, -4):
        s = K.ik(xyz, math.radians(deg), seed=seed)
        if s.ok:
            good = s
            break
        bad = math.radians(deg)
    if good is None:
        return s
    a = good.pitch
    for _ in range(8):               # steepest feasible angle, so it changes smoothly with reach
        m = 0.5 * (a + bad)
        s = K.ik(xyz, m, seed=seed)
        if s.ok:
            good, a = s, m
        else:
            bad = m
    return good


def polar(xy) -> np.ndarray:
    return np.array([math.hypot(xy[0] - K.BASE_X, xy[1]), math.atan2(xy[1], xy[0] - K.BASE_X)])


@dataclass
class Output:
    p: np.ndarray            # (r, yaw, z) commanded
    gripper: float
    do: Do
    target: str              # cube name, "bowl" or ""


class Brain:
    def __init__(self, cfg: BrainConfig, pos_open: float, pos_closed: float):
        self.c = cfg
        self.pos_open, self.pos_closed = pos_open, pos_closed
        self.assist = True
        self.p = np.array([0.15, 0.0, cfg.hover_z])
        self.reset()

    def reset(self) -> None:
        self.do, self._t = Do.FREE, 0.0
        self.shut = False
        self.held: str | None = None
        self.target = ""
        self.note = ""                     # shown instead of the hint for a moment
        self._note_s = 0.0
        self._tries = 0
        self._switch_s = 0.0
        self._spot = np.zeros(2)           # where the current grab / release happens (x, y)
        self._down_z = self.c.grasp_z
        self._closed_s = self._open_s = 0.0
        self._armed = False                # a close counts only after an open hand
        self._last: np.ndarray | None = None
        self._vel = np.zeros(2)

    def sync(self, q) -> None:
        """Start from where the arm is, so nothing jumps."""
        xyz = K.fk(q)[0]
        self.p = np.array([*polar(xyz[:2]), xyz[2]])
        self._last = None

    @property
    def auto(self) -> bool:
        return self.do in AUTO

    # ------------------------------------------------------------ small parts
    def _go(self, do: Do) -> None:
        self.do, self._t = do, 0.0

    def _say(self, s: str) -> None:
        self.note, self._note_s = s, 2.5

    def _move(self, goal, dt: float, speed: float) -> bool:
        """Straight in (radius, yaw, height): the base swings instead of cutting across itself."""
        d = np.asarray(goal, float) - self.p
        n = math.sqrt(d[0] ** 2 + (d[1] * max(self.p[0], 0.05)) ** 2 + d[2] ** 2)
        if n <= speed * dt:
            self.p = np.array(goal, float)
            return True
        self.p = self.p + d * (speed * dt / n)
        return False

    def _in_bowl(self, xy) -> bool:
        return math.hypot(xy[0] - self.c.bowl[0], xy[1] - self.c.bowl[1]) < self.c.bowl_radius

    def _pick_target(self, pointer, cubes: dict, dt: float) -> str:
        """Nearest goal to where the hand will be in `lookahead` s; the present one gets a bonus."""
        c = self.c
        if not self.assist:
            return ""
        if pointer is None:
            return self.target if self.target == "bowl" or self.target in cubes else ""
        if self.held:
            goals = {"bowl": self.c.bowl}
        else:
            goals = {n: v[:2] for n, v in cubes.items() if v[2] < 0.04 and not self._in_bowl(v)}
        ahead = np.asarray(pointer) + self.c.lookahead * self._vel
        best, cost = "", self.c.intent_radius
        for n, g in goals.items():
            d = math.hypot(ahead[0] - g[0], ahead[1] - g[1]) - (self.c.stick if n == self.target else 0.0)
            if d < cost:
                best, cost = n, d
        if best == self.target:
            self._switch_s = 0.0
            return best
        self._switch_s += dt
        if self._switch_s < c.switch_s and self.target in goals:
            return self.target              # a new target must last a moment
        self._switch_s = 0.0
        return best

    def _pull(self, pointer, cubes: dict) -> np.ndarray:
        if not self.target:
            return np.asarray(pointer, float)
        g = np.asarray(self.c.bowl if self.target == "bowl" else cubes[self.target][:2], float)
        d = float(np.linalg.norm(g - pointer))
        u = np.clip((self.c.pull_far - d) / (self.c.pull_far - self.c.pull_near), 0, 1)
        return pointer + u * u * (3 - 2 * u) * (g - pointer)

    # ------------------------------------------------------------ one control tick
    def step(self, dt: float, pointer, closed: bool | None, cubes: dict) -> Output:
        """`pointer`: filtered hand position on the table (x, y), None = not seen.
        `closed`: True fist/pinch, False open, None = unclear or not seen (changes nothing)."""
        c = self.c
        self._t += dt
        self._note_s -= dt
        if self._note_s <= 0:
            self.note = ""
        self._closed_s = self._closed_s + dt if closed is True else 0.0
        self._open_s = self._open_s + dt if closed is False else 0.0
        is_open = self._open_s >= c.open_hold_s
        is_closed = self._closed_s >= c.close_hold_s
        if is_open:
            self._armed = True
        if pointer is not None:
            pointer = np.asarray(pointer, float)
            if self._last is not None:
                a = min(1.0, dt / 0.2)
                self._vel += a * ((pointer - self._last) / dt - self._vel)
            self._last = pointer

        do = self.do
        if do in (Do.FREE, Do.CARRY):
            self.target = self._pick_target(pointer, cubes, dt)
            if pointer is not None:
                goal = np.array([*polar(self._pull(pointer, cubes)), c.hover_z])
                goal[0] = min(max(goal[0], c.r[0]), c.r[1])
                self._move(goal, dt, c.carry_speed if self.held else c.speed)

        if do == Do.FREE:
            self.shut = False
            if is_closed and self._armed:
                self._armed = False
                if self.target or not self.assist:
                    self._tries = 0
                    self._spot = (np.array(cubes[self.target][:2], float) if self.target
                                  else np.array([K.BASE_X + self.p[0] * math.cos(self.p[1]),
                                                 self.p[0] * math.sin(self.p[1])]))
                    self._go(Do.ALIGN)
                else:
                    self._say("no cube near: move over one first")
        elif do in (Do.ALIGN, Do.LOWER):
            if is_open:
                self._go(Do.RISE)
            elif do == Do.ALIGN:
                if self._move([*polar(self._spot), c.hover_z], dt, c.speed):
                    self._go(Do.LOWER)
            elif self._move([*polar(self._spot), c.grasp_z], dt, c.down_speed):
                self._go(Do.GRIP)
        elif do == Do.GRIP:
            self.shut = self._t >= c.settle_s
            if self._t >= c.settle_s + c.grip_s:
                self._go(Do.LIFT)
        elif do == Do.LIFT:
            if self._move([self.p[0], self.p[1], c.hover_z], dt, c.lift_speed):
                self._check_grip(cubes)
        elif do == Do.CARRY:
            if self.held not in cubes or cubes[self.held][2] < c.held_z:
                self._say("dropped it: close your hand to try again")
                self.held, self.shut = None, False
                self._go(Do.FREE)
            elif is_open:
                self._start_release(cubes)
        elif do == Do.PLACE:
            if self._move([*polar(self._spot), c.hover_z], dt, c.carry_speed):
                self._go(Do.DOWN)
        elif do == Do.DOWN:
            if self._move([*polar(self._spot), self._down_z], dt, c.down_speed):
                self._go(Do.RELEASE)
        elif do == Do.RELEASE:
            self.shut = self._t < c.settle_s
            if self._t >= c.settle_s + c.release_s:
                self.held = None
                self._go(Do.RISE)
        elif do == Do.RISE:
            self.shut = False
            if self._move([self.p[0], self.p[1], c.hover_z], dt, c.speed):
                self._go(Do.FREE)
        return Output(self.p.copy(), self.pos_closed if self.shut else self.pos_open, self.do, self.target)

    def _check_grip(self, cubes: dict) -> None:
        """Do I really hold something? If not: open, look where the cube is now, try once more."""
        tip = np.array([K.BASE_X + self.p[0] * math.cos(self.p[1]), self.p[0] * math.sin(self.p[1])])
        up = [n for n, v in cubes.items() if v[2] > self.c.held_z and np.hypot(*(np.array(v[:2]) - tip)) < 0.04]
        if up:
            self.held = up[0]
            self._go(Do.CARRY)
            return
        self.shut = False
        if self.assist and self._tries < 1 and self.target in cubes:
            self._tries += 1
            self._spot = np.array(cubes[self.target][:2], float)
            self._say("missed: trying again")
            self._go(Do.ALIGN)
        else:
            self._say("missed: move over the cube and close your hand")
            self._go(Do.FREE)

    def _start_release(self, cubes: dict) -> None:
        c = self.c
        tip = np.array([K.BASE_X + self.p[0] * math.cos(self.p[1]), self.p[0] * math.sin(self.p[1])])
        if self.target == "bowl" or self._in_bowl(tip):
            others = [np.array(v[:2]) for k, v in cubes.items() if k != self.held and self._in_bowl(v)]
            r0, th = polar(c.bowl)
            spots = [np.array([K.BASE_X + (r0 + d) * math.cos(th), (r0 + d) * math.sin(th)]) for d in c.bowl_slots]
            # the spot furthest from what is already there, so nothing is stacked (first one when empty)
            self._spot = max(spots, key=lambda s: round(min((np.hypot(*(s - o)) for o in others), default=1.0), 3))
            self._down_z = c.bowl_z
        elif any(np.hypot(*(np.array(v[:2]) - tip)) < 0.05 for k, v in cubes.items() if k != self.held):
            self._say("another cube is here: move a little")
            return
        elif np.hypot(*(tip - c.bowl)) < 0.10:
            self._say("bowl edge: move onto the bowl or away from it")
            return
        else:
            self._spot, self._down_z = tip, c.grasp_z + 0.002
        self._go(Do.PLACE)

    def hint(self) -> str:
        if self.note:
            return self.note
        t = self.target.replace("_cube", "").upper()
        return {
            Do.FREE: f"{t}: CLOSE your hand to grab it" if t else
                     ("put your hand over a cube" if self.assist else "CLOSE your hand to grab straight below"),
            Do.CARRY: "OPEN your hand to drop it in the bowl" if t == "BOWL" else "carry it to the bowl",
            Do.ALIGN: "I've got it: lining up", Do.LOWER: "I've got it: lowering", Do.GRIP: "gripping",
            Do.LIFT: "lifting", Do.PLACE: "placing it", Do.DOWN: "placing it", Do.RELEASE: "letting go",
            Do.RISE: "done",
        }[self.do]
