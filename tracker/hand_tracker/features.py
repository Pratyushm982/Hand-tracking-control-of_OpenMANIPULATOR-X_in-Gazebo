"""Landmarks -> the small human-side feature vector sent in a HandFrame.

Pure numpy, no MediaPipe or OpenCV, so it is unit-tested on synthetic landmark sets.

MediaPipe world landmarks (pose and hand) are metric, in camera-aligned axes:
    x = image right, y = image down, z = away from the camera (smaller = closer).
For a person facing an un-mirrored camera, image right is the person's LEFT. HandFrame uses the
person frame (teleop_core.protocol): x towards the camera (forward), y the person's left, z up:
    person = (-z, +x, -y) of the MediaPipe vector.

Features:
- reach: (right wrist - right shoulder) in the person frame, divided by the arm length
  L = |shoulder-elbow| + |elbow-wrist| (calibrated value if given, else a running median).
- pitch: angle of the palm direction wrist(0) -> middle MCP(9) below horizontal, from the hand
  world landmarks: flat hand pointing forward -> 0, hand pointing down -> pi/2, up -> negative.
  Palm landmarks only, so pinching does not move it.
- pinch: |thumb tip(4) - index tip(8)| / |wrist(0) - middle MCP(9)| (hand world landmarks):
  ~0.1 touching, ~1+ wide open; independent of distance to the camera.
- depth alternative (raw["fore"]): forward reach from arm foreshortening in the image,
  sqrt(1 - (l2d / l2d_max)^2), compared with world z in the Phase 5 bench.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

# Pose landmark indices (subject's right side).
R_SHOULDER, R_ELBOW, R_WRIST = 12, 14, 16
L_SHOULDER = 11
# Hand landmark indices.
H_WRIST, H_THUMB_TIP, H_INDEX_TIP, H_MIDDLE_MCP = 0, 4, 8, 9

MIN_POSE_VIS = 0.5
MAX_HAND_POSE_GAP = 0.12  # normalised image distance between hand wrist and pose wrist


def to_person(v) -> np.ndarray:
    """MediaPipe camera-aligned vector(s) -> person frame (forward, left, up)."""
    v = np.asarray(v, dtype=float)
    return np.stack([-v[..., 2], v[..., 0], -v[..., 1]], axis=-1)


@dataclass
class Landmarks:
    """One frame of landmarks, as plain arrays (None when not detected)."""
    pose_world: np.ndarray | None = None   # (33, 3) metres
    pose_img: np.ndarray | None = None     # (33, 2) normalised image coords (x right, y down)
    pose_vis: np.ndarray | None = None     # (33,) visibility in [0, 1]
    hand_world: np.ndarray | None = None   # (21, 3) metres, hand-centred
    hand_img: np.ndarray | None = None     # (21, 2) normalised image coords
    left_img: np.ndarray | None = None     # (21, 2) the other hand (arm-copy mode only)
    hand_score: float = 0.0                # detector confidence (1.0 if the model gives none)
    image_aspect: float = 16 / 9           # width / height, to measure image lengths fairly


@dataclass
class Features:
    valid: bool
    pose_conf: float
    hand_conf: float
    reach: np.ndarray
    pitch: float
    pinch: float
    arm_length: float
    reason: str = ""
    raw: dict = field(default_factory=dict)
    pos_valid: bool = False   # D41: arm seen, reach usable (enough for table control)
    hand_ok: bool = False     # hand seen at the right wrist, pitch/pinch usable
    arm: dict = field(default_factory=dict)   # modes arm (D44) and brain (D46): extra measurements


def palm_pitch(hand_world) -> float:
    d = np.asarray(hand_world[H_MIDDLE_MCP], float) - np.asarray(hand_world[H_WRIST], float)
    down = d[1]                       # image y is down
    horiz = math.hypot(d[0], d[2])
    return math.atan2(down, horiz)


def pinch_ratio(hand_world) -> float:
    h = np.asarray(hand_world, float)
    palm = np.linalg.norm(h[H_MIDDLE_MCP] - h[H_WRIST])
    if palm < 1e-6:
        return math.nan
    return float(np.linalg.norm(h[H_THUMB_TIP] - h[H_INDEX_TIP]) / palm)


class FeatureExtractor:
    """Stateful: keeps a running arm-length estimate and the longest image arm length seen."""

    def __init__(self, arm_length: float | None = None, history: int = 90):
        self.fixed_length = arm_length
        self._lengths: deque[float] = deque(maxlen=history)
        self._l2d_max = 0.0

    def arm_length(self) -> float:
        if self.fixed_length:
            return float(self.fixed_length)
        return float(np.median(self._lengths)) if self._lengths else math.nan

    def __call__(self, lm: Landmarks) -> Features:
        nan3 = np.full(3, np.nan)
        if lm.pose_world is None or lm.pose_vis is None:
            return Features(False, 0.0, float(lm.hand_score if lm.hand_world is not None else 0.0),
                            nan3, math.nan, math.nan, self.arm_length(), "no pose")
        vis = lm.pose_vis
        pose_conf = float(min(vis[R_SHOULDER], vis[R_ELBOW], vis[R_WRIST]))
        hand_ok = lm.hand_world is not None
        hand_conf = float(lm.hand_score) if hand_ok else 0.0

        S, E, W = (np.asarray(lm.pose_world[i], float) for i in (R_SHOULDER, R_ELBOW, R_WRIST))
        length_now = float(np.linalg.norm(S - E) + np.linalg.norm(E - W))
        if pose_conf >= MIN_POSE_VIS and length_now > 0.2:
            self._lengths.append(length_now)
        L = self.arm_length()
        if not math.isfinite(L) or L <= 0:
            L = length_now
        reach = to_person(W - S) / L

        raw = {"L_now": round(length_now, 4), "fore": math.nan}
        if lm.pose_img is not None:
            a = lm.image_aspect
            s2, w2 = lm.pose_img[R_SHOULDER], lm.pose_img[R_WRIST]
            l2d = math.hypot((w2[0] - s2[0]) * a, w2[1] - s2[1])
            if pose_conf >= MIN_POSE_VIS:
                self._l2d_max = max(self._l2d_max, l2d)
            if self._l2d_max > 0:
                raw["fore"] = math.sqrt(max(0.0, 1.0 - min(1.0, l2d / self._l2d_max) ** 2))

        pitch = pinch = math.nan
        reason = ""
        if hand_ok:
            pitch = palm_pitch(lm.hand_world)
            pinch = pinch_ratio(lm.hand_world)
            if lm.hand_img is not None and lm.pose_img is not None:
                a = lm.image_aspect
                g = lm.hand_img[H_WRIST] - lm.pose_img[R_WRIST]
                gap = math.hypot(g[0] * a, g[1])
                raw["hand_pose_gap"] = round(gap, 4)
                if gap > MAX_HAND_POSE_GAP:
                    reason = "hand is not the right hand"
        else:
            reason = "no hand"
        if pose_conf < MIN_POSE_VIS:
            reason = "right arm not visible"
        pos_valid = pose_conf >= MIN_POSE_VIS and bool(np.all(np.isfinite(reach)))
        hand_ok = hand_ok and reason == "" and math.isfinite(pitch) and math.isfinite(pinch)
        valid = (not reason) and pos_valid and hand_ok
        if not valid and not reason:
            reason = "non-finite feature"
        return Features(valid, pose_conf, hand_conf, reach, pitch, pinch, L, reason, raw,
                        pos_valid=pos_valid, hand_ok=hand_ok)


PALM_REF = 0.2  # palm length / image height that counts as "depth 0" (~50 cm from a webcam)


def hand_only(lm: Landmarks) -> Features:
    """D43, hand-follow mode. reach = (forward, left, up) from the image alone:
    forward = ln(palm size / PALM_REF) (nearer the camera = bigger = forward), left/up = palm
    centre from the image centre, in image heights. The camera image is un-mirrored, so image
    right is the person's left."""
    nan3 = np.full(3, np.nan)
    if lm.hand_world is None or lm.hand_img is None:
        return Features(False, 0.0, 0.0, nan3, math.nan, math.nan, math.nan, "show your hand")
    p = np.asarray(lm.hand_img, float) * (lm.image_aspect, 1.0)
    # two palm measures; the longer one is the less foreshortened when the hand tilts
    size = max(np.linalg.norm(p[9] - p[0]), 1.25 * np.linalg.norm(p[17] - p[5]))
    pinch = pinch_ratio(lm.hand_world)
    if size < 1e-3 or not math.isfinite(pinch):
        return Features(False, 0.0, 0.0, nan3, math.nan, math.nan, math.nan, "hand unclear")
    c = 0.5 * (p[0] + p[9])
    reach = np.array([math.log(size / PALM_REF), c[0] - 0.5 * lm.image_aspect, 0.5 - c[1]])
    conf = float(lm.hand_score)
    return Features(True, conf, conf, reach, 0.0, pinch, math.nan, "", {}, True, True)


def arm_copy(lm: Landmarks) -> Features:
    """D44, arm-copy mode. Valid while the right arm is seen; `arm` holds whatever else is seen."""
    from .arm_angles import measure
    m = measure(lm.pose_img, lm.pose_vis, lm.hand_img, lm.left_img, lm.hand_world, lm.image_aspect)
    ok = m["shoulder"] is not None
    hand = ok and m["pinch"] is not None and m["wrist"] is not None
    conf = 0.0 if lm.pose_vis is None else float(min(lm.pose_vis[i] for i in (R_SHOULDER, R_ELBOW, R_WRIST)))
    return Features(ok, conf, 1.0 if hand else 0.0, np.zeros(3), 0.0, m["pinch"] if hand else math.nan,
                    math.nan, "" if ok else "right arm not in view", {}, pos_valid=ok, hand_ok=hand,
                    arm={k: round(float(v), 4) for k, v in m.items() if v is not None})


def brain_hand(lm: Landmarks, cfg) -> Features:
    """D46, brain mode: hand position as in hand_only, plus arm["closed"] = 1 (fist or pinch),
    0 (open), absent when unclear."""
    from teleop_core.brain import hand_closed
    f = hand_only(lm)
    if not f.valid:
        return f
    w = np.asarray(lm.hand_world, float)
    palm = float(np.linalg.norm(w[9] - w[0])) or 1e-6
    width = float(np.linalg.norm(w[17] - w[5])) or 1e-6
    openness = float(np.linalg.norm(w[[8, 12, 16, 20]] - w[0], axis=1).mean()) / palm
    pinch = float(np.linalg.norm(w[4] - w[8])) / width
    f.arm = {"openness": round(openness, 3), "gap": round(pinch, 3)}
    closed = hand_closed(openness, pinch, cfg)
    if closed is not None:
        f.arm["closed"] = float(closed)
    return f
