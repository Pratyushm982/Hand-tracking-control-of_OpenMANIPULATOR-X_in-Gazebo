"""Arm-copy mode (D44) window: the mirrored webcam with both arms, and beside it the robot drawn
from its measured joints: from the side (forward = right, so it moves like the person's right arm
on screen) and from above. Also the run recorder: that window as a video plus one JSON line per
frame, so what the person did and what the robot did can be compared afterwards.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from teleop_core import kinematics as K

from .overlay import CUBE_BGR, draw_map

CAM_W, CAM_H, SIDE_W = 800, 450, 300
KEYS = "q quit | space hold | h home | r new trial"


def _text(img, s, xy, size=0.5, colour=(255, 255, 255), thick=1):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, size, colour, thick, cv2.LINE_AA)


def side_points(q) -> list[tuple[float, float]]:
    """(r, z) of base, joint2, joint3, joint4 and the gripper tip, in the arm's own plane (m)."""
    p2 = q[1] + q[2]
    pts = [(0.0, 0.0), (0.0, K.SHOULDER_Z)]
    for th, a, c in ((q[1], K.L1X, K.L1Z), (p2, K.L2, 0.0), (p2 + q[3], K.L3, 0.0)):
        dx, dz = K._rot(th, a, c)
        pts.append((pts[-1][0] + dx, pts[-1][1] + dz))
    return pts


def draw_side(panel: np.ndarray, robot, fresh: bool) -> None:
    h, w = panel.shape[:2]
    scale, ox, oz = 420.0, 95, h - 22
    px = lambda r, z: (int(ox + r * scale), int(oz - z * scale))
    cv2.line(panel, (0, oz), (w, oz), (120, 120, 120), 2)
    _text(panel, "robot, from the side", (8, 16), 0.42)
    if not fresh or not getattr(robot, "q", None):
        _text(panel, "no robot data", (90, h // 2), 0.5, (0, 0, 255))
        return
    yaw = robot.q[0]
    for name, (x, y, z) in robot.cubes.items():      # cubes near the arm's plane only
        dx = x - K.BASE_X
        r, off = dx * math.cos(yaw) + y * math.sin(yaw), -dx * math.sin(yaw) + y * math.cos(yaw)
        if abs(off) < 0.03:
            a, b = px(r - 0.015, z + 0.015), px(r + 0.015, z - 0.015)
            cv2.rectangle(panel, a, b, CUBE_BGR.get(name, (200, 200, 200)), -1)
    pts = [px(*p) for p in side_points(robot.q)]
    for i, c in enumerate(((150, 150, 150), (0, 200, 255), (0, 255, 0), (255, 120, 0))):
        cv2.line(panel, pts[i], pts[i + 1], c, 7, cv2.LINE_AA)   # same colours as the person's arm
    for p in pts[1:4]:
        cv2.circle(panel, p, 5, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(panel, pts[-1], 6, (0, 0, 255) if robot.grip < 0.3 else (255, 255, 255), -1 if robot.grip < 0.3 else 2)


def draw(image, lm, f, status: dict, robot, robot_age: float) -> np.ndarray:
    out = np.zeros((CAM_H, CAM_W + SIDE_W, 3), np.uint8)
    cam = cv2.flip(cv2.resize(image, (CAM_W, CAM_H), interpolation=cv2.INTER_AREA), 1)
    pt = lambda p: (int((1 - p[0]) * CAM_W), int(p[1] * CAM_H))
    if lm.pose_img is not None:
        P = lm.pose_img
        for a, b, c in ((11, 13, (160, 160, 160)), (13, 15, (160, 160, 160)), (12, 14, (0, 200, 255)), (14, 16, (0, 255, 0))):
            cv2.line(cam, pt(P[a]), pt(P[b]), c, 4, cv2.LINE_AA)
    if lm.hand_img is not None:
        cv2.line(cam, pt(lm.hand_img[0]), pt(lm.hand_img[9]), (255, 120, 0), 4, cv2.LINE_AA)
        cv2.line(cam, pt(lm.hand_img[4]), pt(lm.hand_img[8]), (0, 0, 255), 2, cv2.LINE_AA)
    if lm.left_img is not None:
        for p in lm.left_img:
            cv2.circle(cam, pt(p), 2, (200, 0, 200), -1)
    fresh = robot is not None and robot_age < 1.0
    a = f.arm
    seen = [("right arm", "shoulder" in a), ("right hand", "wrist" in a), ("left hand", "left_open" in a)]
    for i, (name, ok) in enumerate(seen):
        _text(cam, name + (" OK" if ok else " NOT SEEN"), (10 + 190 * i, 20), 0.5, (0, 255, 0) if ok else (0, 0, 255))
    _text(cam, f"{status['fps']:.0f} FPS  {status['ms_total']:.0f} ms" + ("  HOLD (space)" if status["hold"] else "")
          + ("  REC" if status["rec"] else ""), (CAM_W - 210, 20), 0.45)
    hint = robot.hint if fresh else "waiting for the robot"
    cv2.rectangle(cam, (0, CAM_H - 54), (CAM_W, CAM_H), (0, 0, 0), -1)
    frozen = fresh and "FROZEN" in robot.assist
    _text(cam, hint, (10, CAM_H - 28), 0.8, (255, 200, 0) if frozen else (0, 255, 255), 2)
    _text(cam, KEYS, (10, CAM_H - 8), 0.4)
    out[:, :CAM_W] = cam
    draw_side(out[:225, CAM_W:], robot, fresh)
    draw_map(out[225:], robot, robot_age)
    return out


class Recorder:
    """data/recordings/<time>/: run.mkv (the window, constant 25 FPS) and frames.jsonl."""

    FPS = 25.0

    def __init__(self, root: Path):
        self.dir = root / time.strftime("%Y%m%d_%H%M%S")
        self.dir.mkdir(parents=True)
        self.video = cv2.VideoWriter(str(self.dir / "run.mkv"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     self.FPS, (CAM_W + SIDE_W, CAM_H))
        self.log = open(self.dir / "frames.jsonl", "x", encoding="utf-8")
        self.t0: float | None = None
        self.n = 0

    def add(self, img, t_capture_ns: int, arm: dict, robot) -> None:
        t = t_capture_ns / 1e9
        self.t0 = t if self.t0 is None else self.t0
        due = int((t - self.t0) * self.FPS) + 1       # repeat or skip, so the video plays in real time
        for _ in range(min(due - self.n, 50)):
            self.video.write(img)
        self.n = max(self.n, due)
        self.log.write(json.dumps({"t_capture_ns": t_capture_ns, "video_frame": self.n - 1, "arm": arm,
                                   "robot": None if robot is None else {
                                       "state": robot.state, "q": robot.q, "ee": robot.ee, "grip": robot.grip,
                                       "assist": robot.assist, "cubes": robot.cubes, "trial": robot.trial,
                                       "in_bowl": robot.in_bowl}}) + "\n")

    def close(self) -> None:
        self.video.release()
        self.log.close()
