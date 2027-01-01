"""Brain mode (D46) window: the table drawn over the mirrored webcam picture, so a hand over a drawn
cube is the robot over the real one. Beside it the robot from the side and the map from above."""

from __future__ import annotations

import cv2
import numpy as np

from teleop_core.brain import TableMap

from .arm_view import CAM_H, CAM_W, SIDE_W, _text, draw_side
from .overlay import CUBE_BGR, HAND_EDGES, draw_map

KEYS = "q quit | c table to my hand | g robot help on/off | r new trial | h home | space hold"


def draw(image, lm, f, status: dict, robot, robot_age: float, table: TableMap) -> np.ndarray:
    out = np.zeros((CAM_H, CAM_W + SIDE_W, 3), np.uint8)
    cam = cv2.flip(cv2.resize(image, (CAM_W, CAM_H), interpolation=cv2.INTER_AREA), 1)
    fresh = robot is not None and robot_age < 1.0
    # hand coordinates (left +, up +, image heights, from the centre) -> mirrored pixels
    px = lambda h: (int(CAM_W / 2 - h[0] * CAM_H), int(CAM_H / 2 - h[1] * CAM_H))
    at = lambda xy: px(table.to_hand(xy))
    c = table.c
    x0, y0 = px(table.centre + c.box_half)
    x1, y1 = px(table.centre - c.box_half)
    a, b = (min(x0, x1), min(y0, y1)), (max(x0, x1), max(y0, y1))
    a, b = (max(a[0], 0), max(a[1], 0)), (min(b[0], CAM_W), min(b[1], CAM_H))
    roi = cam[a[1]:b[1], a[0]:b[0]]
    roi[:] = (roi * 0.6 + np.array([45, 45, 45]) * 0.4).astype(np.uint8)
    cv2.rectangle(cam, a, b, (220, 220, 220), 1, cv2.LINE_AA)
    _text(cam, "far", (a[0] + 6, a[1] + 16), 0.4)
    _text(cam, "near the robot", (a[0] + 6, b[1] - 6), 0.4)
    target = robot.target if fresh else ""
    bp = at(c.bowl)
    cv2.circle(cam, bp, 24, (0, 255, 255) if target == "bowl" else (230, 230, 230), 4 if target == "bowl" else 2, cv2.LINE_AA)
    _text(cam, "bowl", (bp[0] - 16, bp[1] + 5), 0.42)
    if fresh:
        for name, (x, y, z) in robot.cubes.items():
            p = at((x, y))
            s = 13 if z < 0.045 else 17
            cv2.rectangle(cam, (p[0] - s, p[1] - s), (p[0] + s, p[1] + s), CUBE_BGR.get(name, (200, 200, 200)), -1)
            if name == target:
                cv2.rectangle(cam, (p[0] - s - 7, p[1] - s - 7), (p[0] + s + 7, p[1] + s + 7), (0, 255, 255), 3)
        g = at(robot.ee[:2])                                   # where the gripper really is
        cv2.drawMarker(cam, g, (0, 0, 0), cv2.MARKER_CROSS, 30, 5)
        cv2.drawMarker(cam, g, (255, 255, 255), cv2.MARKER_CROSS, 28, 2)
    if lm.hand_img is not None:
        P = [(int((1 - p[0]) * CAM_W), int(p[1] * CAM_H)) for p in lm.hand_img]
        col = (0, 0, 255) if f.arm.get("closed") == 1.0 else (0, 220, 0)
        for i, j in HAND_EDGES:
            cv2.line(cam, P[i], P[j], col, 2, cv2.LINE_AA)
        h = px((f.reach[1], f.reach[2]))
        cv2.circle(cam, h, 9, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(cam, h, 9, col, 3, cv2.LINE_AA)
    ok = f.hand_ok
    st = ("hand CLOSED" if f.arm.get("closed") == 1.0 else "hand open" if f.arm.get("closed") == 0.0 else "hand seen") if ok else "hand NOT SEEN"
    _text(cam, st, (10, 20), 0.55, (0, 255, 0) if ok else (0, 0, 255), 1)
    if fresh:
        on = "HELP OFF" not in robot.assist
        _text(cam, "robot help ON (g)" if on else "robot help OFF (g)", (160, 20), 0.5, (0, 255, 255) if on else (180, 180, 180))
        if robot.trial:
            _text(cam, f"{robot.trial_label or 'trial ' + str(robot.trial)}: {robot.trial_s:.0f} s" + ("  RED CUBE IN!" if robot.in_bowl else ""), (350, 20), 0.5,
                  (0, 255, 0) if robot.in_bowl else (255, 255, 255))
    _text(cam, f"{status['fps']:.0f} FPS {status['ms_total']:.0f} ms" + ("  HOLD" if status["hold"] else "")
          + ("  REC" if status["rec"] else ""), (CAM_W - 190, 20), 0.45)
    cv2.rectangle(cam, (0, CAM_H - 54), (CAM_W, CAM_H), (0, 0, 0), -1)
    _text(cam, robot.hint if fresh else "waiting for the robot", (10, CAM_H - 27), 0.8, (0, 255, 255), 2)
    _text(cam, KEYS, (10, CAM_H - 8), 0.4)
    out[:, :CAM_W] = cam
    draw_side(out[:225, CAM_W:], robot, fresh)
    draw_map(out[225:], robot, robot_age)
    return out
