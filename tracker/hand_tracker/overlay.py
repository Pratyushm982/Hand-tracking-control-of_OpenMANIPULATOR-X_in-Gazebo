"""OpenCV preview: arm + hand skeleton, validity, FPS, per-stage times and key help, plus (Phase 7)
the robot's top-down map from its status messages and the calibration instructions.

Drawn on a mirrored copy of the frame (it feels like a mirror to the user); landmarks are
mirrored to match. The processed frame itself is never mirrored.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .features import R_ELBOW, R_SHOULDER, R_WRIST, Features, Landmarks

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
              (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
              (17, 18), (18, 19), (19, 20)]
KEY_HELP = "q quit | space hold | h home | r new trial | g assist | p pause sending"

CUBE_BGR = {"red_cube": (40, 40, 230), "green_cube": (60, 190, 60), "blue_cube": (220, 120, 40)}
BOWL_XY, BOWL_HALF = (0.06, -0.17), (0.065, 0.05)   # pick_place.sdf (outer half-sizes)
MAP_X, MAP_Y = (-0.04, 0.30), (-0.27, 0.27)       # robot x (up on screen), y (left on screen)


def _pt(xy, w, h):
    return int((1.0 - xy[0]) * w), int(xy[1] * h)


def _map_pt(x, y, ox, oy, size):
    u = (MAP_Y[1] - y) / (MAP_Y[1] - MAP_Y[0])
    v = (MAP_X[1] - x) / (MAP_X[1] - MAP_X[0])
    return int(ox + u * size), int(oy + v * size)


def draw_map(out: np.ndarray, robot, age_s: float) -> None:
    """Top-down map (robot +x up, +y left, base at the bottom) and a height bar, top-right."""
    h, w = out.shape[:2]
    size = 160
    ox, oy = w - size - 46, 8
    panel = out[oy:oy + size, ox:ox + size + 38]
    panel[:] = (panel * 0.35).astype(np.uint8)
    if robot is None or age_s > 1.0:
        cv2.putText(out, "no robot status", (ox + 40, oy + size // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 255), 1, cv2.LINE_AA)
        return
    # bowl (rotated to face the base, like the world file)
    yaw = math.atan2(BOWL_XY[1], BOWL_XY[0])
    c, s_ = math.cos(yaw), math.sin(yaw)
    corners = [(BOWL_XY[0] + c * dx - s_ * dy, BOWL_XY[1] + s_ * dx + c * dy)
               for dx, dy in ((-BOWL_HALF[0], -BOWL_HALF[1]), (BOWL_HALF[0], -BOWL_HALF[1]), (BOWL_HALF[0], BOWL_HALF[1]), (-BOWL_HALF[0], BOWL_HALF[1]))]
    pts = np.array([_map_pt(x, y, ox, oy, size) for x, y in corners], np.int32)
    cv2.polylines(out, [pts], True, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.circle(out, _map_pt(0.0, 0.0, ox, oy, size), 7, (150, 150, 150), -1)          # base
    px = size / (MAP_X[1] - MAP_X[0])
    for name, (x, y, z) in robot.cubes.items():
        p = _map_pt(x, y, ox, oy, size)
        r = max(2, int(0.015 * px))
        cv2.rectangle(out, (p[0] - r, p[1] - r), (p[0] + r, p[1] + r), CUBE_BGR.get(name, (200, 200, 200)), -1)
    ex, ey, ez = robot.ee
    g = _map_pt(ex, ey, ox, oy, size)
    closed = robot.grip < 0.3
    col = (0, 220, 255) if robot.state == "TRACKING" else (0, 140, 255) if robot.state == "HOLD" else (160, 160, 160)
    cv2.circle(out, g, 7, col, -1 if closed else 2, cv2.LINE_AA)
    cv2.line(out, (g[0] - 10, g[1]), (g[0] + 10, g[1]), col, 1)
    # height bar: 0 .. 0.20 m, table at 0, cube top at 0.03
    bx, by0, by1 = ox + size + 12, oy + 10, oy + size - 10
    zmax = 0.20
    cv2.rectangle(out, (bx, by0), (bx + 14, by1), (120, 120, 120), 1)
    zy = lambda z: int(by1 - (min(max(z, 0.0), zmax) / zmax) * (by1 - by0))
    cv2.line(out, (bx - 3, zy(0.03)), (bx + 17, zy(0.03)), (40, 40, 230), 1)
    cv2.rectangle(out, (bx + 2, zy(ez)), (bx + 12, by1), col, -1)
    cv2.putText(out, f"{ez * 100:.0f}cm", (bx - 8, by1 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    lines = [f"robot {robot.state}" + (f"  {robot.assist}" if getattr(robot, "assist", "") else "")
             + f"  grip {robot.grip * 100:.0f}% open"]
    if robot.trial:
        lines.append(f"{robot.trial_label or 'trial ' + str(robot.trial)}: {robot.trial_s:.0f} s" + ("  IN BOWL!" if robot.in_bowl else ""))
    if robot.clipped:
        lines.append("REACH LIMIT")
    for i, t in enumerate(lines):
        yy = oy + size + 16 + 16 * i
        colr = (0, 0, 255) if t == "REACH LIMIT" else (0, 255, 0) if "IN BOWL" in t else (255, 255, 255)
        cv2.putText(out, t, (ox, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, t, (ox, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colr, 1, cv2.LINE_AA)


def draw_calibration(out: np.ndarray, head: str, text: str, progress: float) -> None:
    h, w = out.shape[:2]
    y0 = h - 92
    band = out[y0:h - 30, :]
    band[:] = (band * 0.3).astype(np.uint8)
    cv2.putText(out, head, (12, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, text, (12, y0 + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(out, (12, y0 + 52), (12 + int((w - 24) * min(1.0, progress)), y0 + 58), (0, 255, 255), -1)


def draw(img: np.ndarray, lm: Landmarks, f: Features, status: dict, crop=None,
         robot=None, robot_age: float = 1e9, calib=None) -> np.ndarray:
    if img.shape[1] > 960:  # draw and show a half-size preview: much cheaper than full HD
        img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
        if crop is not None:
            crop = tuple(v // 2 for v in crop)
    out = cv2.flip(img, 1)
    h, w = out.shape[:2]
    if lm.pose_img is not None:
        pts = [_pt(lm.pose_img[i], w, h) for i in (R_SHOULDER, R_ELBOW, R_WRIST)]
        cv2.line(out, pts[0], pts[1], (255, 200, 0), 3)
        cv2.line(out, pts[1], pts[2], (255, 200, 0), 3)
        for p in pts:
            cv2.circle(out, p, 6, (255, 255, 255), -1)
    if lm.hand_img is not None:
        hp = [_pt(p, w, h) for p in lm.hand_img]
        for a, b in HAND_EDGES:
            cv2.line(out, hp[a], hp[b], (0, 220, 0), 2)
        cv2.line(out, hp[4], hp[8], (0, 0, 255) if f.pinch < 0.35 else (0, 200, 255), 2)
    if crop is not None:
        x0, y0, s = crop
        cv2.rectangle(out, (w - x0 - s, y0), (w - x0, y0 + s), (120, 120, 120), 1)

    ok = f.pos_valid                      # D41: the arm is enough to move the robot
    colour = (0, 200, 0) if ok else (0, 0, 255)
    hand = ("PINCH" if f.pinch < 0.35 else "open") if f.hand_ok else "not seen"
    hand_mode = bool(status.get("hand_mode"))
    lines = [
        ((f"HAND OK: {hand}" if hand_mode else f"ARM OK   hand: {hand}") if ok
         else (f.reason if hand_mode else f"ARM NOT SEEN: {f.reason}")) + f"   {status.get('mode', '')}",
        f"FPS {status.get('fps', 0):.1f}   camera {status.get('cam_fps', 0):.0f}   "
        f"model {status.get('ms_model', 0):.0f} ms   capture->features {status.get('ms_total', 0):.0f} ms",
    ]
    if ok:
        r = f.reach
        lines.append(f"reach fwd {r[0]:+.2f} left {r[1]:+.2f} up {r[2]:+.2f}   "
                     f"pitch {math.degrees(f.pitch):+.0f} deg   pinch {f.pinch:.2f}")
    lines.append(f"pose {f.pose_conf:.2f}  hand {f.hand_conf:.2f}  sent {status.get('sent', 0)}"
                 f"{'  HOLD' if status.get('hold') else ''}{'  PAUSED' if status.get('paused') else ''}")
    y = 20
    for i, t in enumerate(lines):
        cv2.putText(out, t, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, t, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour if i == 0 else (255, 255, 255),
                    1, cv2.LINE_AA)
        y += 20
    if status.get("show_map", True):
        draw_map(out, robot, robot_age)
    hint = getattr(robot, "hint", "") if robot is not None and robot_age < 1.0 else ""
    if hint and calib is None:
        y0 = h - 64
        band = out[y0:h - 26, :]
        band[:] = (band * 0.35).astype(np.uint8)
        cv2.putText(out, hint, (12, y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)
    if calib is None:
        mode = getattr(robot, "assist", "") if robot is not None else ""
        guide = ("hand: left/right, up/down, closer = forward.  hold still = robot locks"
                 if mode.startswith("HAND") else
                 "robot follows your hand: left/right, up/down, forward/back.  pinch = close"
                 if mode == "DIRECT" else
                 "hand left/right = gripper left/right    hand up/down = gripper further/closer")
        cv2.putText(out, guide, (12, h - 70 if hint else h - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, guide, (12, h - 70 if hint else h - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (200, 255, 200), 1, cv2.LINE_AA)
    if calib is not None:
        draw_calibration(out, *calib)
    cv2.putText(out, KEY_HELP, (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out
