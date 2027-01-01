"""MediaPipe Tasks wrappers (VIDEO mode, synchronous) that return plain-array Landmarks.

Backends (plan D7, chosen by the Phase 5 bench):
- "holistic": HolisticLandmarker. Gives pose (+ world) and per-hand (+ world) landmarks; the hand
  is cropped from the pose internally. No hand confidence score -> hand_score 1.0 when present.
- "posehand": PoseLandmarker (lite or full) + HandLandmarker run on a square crop around the
  pose's right wrist (small, far hands are detected better on a crop). With crop=False the hand
  model sees the whole frame and the hand nearest the pose wrist is used.

Images are processed un-mirrored. Which hand is "right" is decided geometrically (nearest the
pose's right wrist), not from MediaPipe's handedness label, which assumes a mirrored selfie image.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from .features import R_ELBOW, R_WRIST, Landmarks

MODELS = Path(__file__).resolve().parents[1] / "models"


def _first(seq):
    """MediaPipe returns per-person lists for Pose/Hand and a flat list for Holistic."""
    if not seq:
        return None
    return seq[0] if isinstance(seq[0], (list, tuple)) else seq


def _arr(lms, dims=3):
    if not lms:
        return None
    if dims == 3:
        return np.array([[p.x, p.y, p.z] for p in lms], dtype=float)
    return np.array([[p.x, p.y] for p in lms], dtype=float)


def _vis(lms):
    return np.array([p.visibility if p.visibility is not None else 0.0 for p in lms], dtype=float)


def _model(name: str) -> str:
    path = MODELS / name
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run tracker\\models\\download_models.py")
    return str(path)


class _Clock:
    """Strictly increasing millisecond timestamps for VIDEO mode."""

    def __init__(self):
        self.last = -1

    def __call__(self, t_ns: int) -> int:
        ms = max(int(t_ns // 1_000_000), self.last + 1)
        self.last = ms
        return ms


class HolisticBackend:
    name = "holistic"

    def __init__(self, min_conf: float = 0.5):
        opts = vision.HolisticLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_model("holistic_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO,
            min_pose_detection_confidence=min_conf, min_hand_landmarks_confidence=min_conf)
        self.det = vision.HolisticLandmarker.create_from_options(opts)
        self.ts = _Clock()

    def __call__(self, bgr: np.ndarray, t_ns: int) -> Landmarks:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        r = self.det.detect_for_video(img, self.ts(t_ns))
        h, w = bgr.shape[:2]
        lm = Landmarks(image_aspect=w / h)
        pose = _first(r.pose_landmarks)
        pose_w = _first(r.pose_world_landmarks)
        if pose and pose_w:
            lm.pose_img, lm.pose_vis, lm.pose_world = _arr(pose, 2), _vis(pose), _arr(pose_w)
        # Pick whichever detected hand is nearest the pose's right wrist.
        best = None
        for img_l, world_l in ((r.right_hand_landmarks, r.right_hand_world_landmarks),
                               (r.left_hand_landmarks, r.left_hand_world_landmarks)):
            img_l, world_l = _first(img_l), _first(world_l)
            if not img_l or not world_l:
                continue
            hi = _arr(img_l, 2)
            d = 0.0 if lm.pose_img is None else float(np.linalg.norm(hi[0] - lm.pose_img[R_WRIST]))
            if best is None or d < best[0]:
                best = (d, hi, _arr(world_l))
        if best is not None:
            lm.hand_img, lm.hand_world, lm.hand_score = best[1], best[2], 1.0
        return lm

    def close(self):
        self.det.close()


class PoseHandBackend:
    name = "posehand"

    def __init__(self, pose_model: str = "lite", crop: bool = True, min_conf: float = 0.5):
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_model(f"pose_landmarker_{pose_model}.task")),
            running_mode=vision.RunningMode.VIDEO, num_poses=1,
            min_pose_detection_confidence=min_conf, min_pose_presence_confidence=min_conf,
            min_tracking_confidence=min_conf))
        self.hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_model("hand_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO, num_hands=1 if crop else 2,
            min_hand_detection_confidence=min_conf, min_hand_presence_confidence=min_conf,
            min_tracking_confidence=min_conf))
        self.crop = crop
        self.name = f"posehand-{pose_model}{'' if crop else '-nocrop'}"
        self.ts_pose, self.ts_hand = _Clock(), _Clock()
        self.last_crop = None  # (x0, y0, side) in pixels, for the overlay

    def _crop_box(self, pose_img, w, h):
        E = pose_img[R_ELBOW] * (w, h)
        W = pose_img[R_WRIST] * (w, h)
        fore = float(np.linalg.norm(W - E))
        side = int(max(160.0, 1.8 * fore))
        c = W + 0.45 * (W - E)  # the hand extends beyond the wrist along the forearm
        x0 = int(np.clip(c[0] - side / 2, 0, max(0, w - side)))
        y0 = int(np.clip(c[1] - side / 2, 0, max(0, h - side)))
        side = min(side, w - x0, h - y0)
        return x0, y0, side

    def __call__(self, bgr: np.ndarray, t_ns: int) -> Landmarks:
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        lm = Landmarks(image_aspect=w / h)
        rp = self.pose.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                        self.ts_pose(t_ns))
        pose, pose_w = _first(rp.pose_landmarks), _first(rp.pose_world_landmarks)
        if not (pose and pose_w):
            self.last_crop = None
            return lm
        lm.pose_img, lm.pose_vis, lm.pose_world = _arr(pose, 2), _vis(pose), _arr(pose_w)

        if self.crop:
            x0, y0, side = self._crop_box(lm.pose_img, w, h)
            self.last_crop = (x0, y0, side)
            sub = np.ascontiguousarray(rgb[y0:y0 + side, x0:x0 + side])
            rh = self.hand.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=sub),
                                            self.ts_hand(t_ns))
            scale, off = np.array([side / w, side / h]), np.array([x0 / w, y0 / h])
        else:
            self.last_crop = None
            rh = self.hand.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                            self.ts_hand(t_ns))
            scale, off = np.ones(2), np.zeros(2)
        best = None
        for i, hl in enumerate(rh.hand_landmarks or []):
            hi = _arr(hl, 2) * scale + off
            d = float(np.linalg.norm(hi[0] - lm.pose_img[R_WRIST]))
            if best is None or d < best[0]:
                score = rh.handedness[i][0].score if rh.handedness and rh.handedness[i] else 1.0
                best = (d, hi, _arr(rh.hand_world_landmarks[i]), score)
        if best is not None:
            lm.hand_img, lm.hand_world, lm.hand_score = best[1], best[2], float(best[3])
        return lm

    def close(self):
        self.pose.close()
        self.hand.close()


class HandBackend:
    """HandLandmarker on the whole frame, one hand (D43: hand-follow mode, no pose)."""
    name = "hand"

    def __init__(self, min_conf: float = 0.5):
        self.hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_model("hand_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO, num_hands=1,
            min_hand_detection_confidence=min_conf, min_hand_presence_confidence=min_conf,
            min_tracking_confidence=min_conf))
        self.ts = _Clock()

    def __call__(self, bgr: np.ndarray, t_ns: int) -> Landmarks:
        h, w = bgr.shape[:2]
        small = cv2.resize(bgr, (640, round(640 * h / w)), interpolation=cv2.INTER_AREA)  # faster
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        r = self.hand.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                       self.ts(t_ns))
        lm = Landmarks(image_aspect=w / h)
        if r.hand_landmarks:
            lm.hand_img = _arr(r.hand_landmarks[0], 2)
            lm.hand_world = _arr(r.hand_world_landmarks[0])
            lm.hand_score = float(r.handedness[0][0].score) if r.handedness else 1.0
        return lm

    def close(self):
        self.hand.close()


class ArmBackend(PoseHandBackend):
    """Pose (lite) plus up to two hands on the whole frame, matched to the pose's wrists (D44)."""

    def __init__(self):
        super().__init__(pose_model="lite", crop=False)
        self.name = "arm"

    def detect(self, bgr: np.ndarray, t_ns: int) -> dict:
        h, w = bgr.shape[:2]
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        rp = self.pose.detect_for_video(img, self.ts_pose(t_ns))
        rh = self.hand.detect_for_video(img, self.ts_hand(t_ns))
        d = dict(pose=None, vis=None, right=None, left=None, right_world=None, aspect=w / h)
        pose = _first(rp.pose_landmarks)
        if not pose:
            return d
        d["pose"], d["vis"] = _arr(pose, 2), _vis(pose)
        best: dict[str, float] = {}
        for i, hl in enumerate(rh.hand_landmarks or []):
            hi = _arr(hl, 2)
            dist = {s: float(np.linalg.norm(hi[0] - d["pose"][k])) for s, k in (("right", R_WRIST), ("left", 15))}
            side = min(dist, key=dist.get)
            if dist[side] < 0.12 and dist[side] < best.get(side, 1.0):
                best[side] = dist[side]
                d[side] = hi
                if side == "right":
                    d["right_world"] = _arr(rh.hand_world_landmarks[i])
        return d

    def __call__(self, bgr: np.ndarray, t_ns: int) -> Landmarks:
        d = self.detect(bgr, t_ns)
        lm = Landmarks(image_aspect=d["aspect"], pose_img=d["pose"], pose_vis=d["vis"],
                       hand_img=d["right"], hand_world=d["right_world"], left_img=d["left"])
        lm.hand_score = 1.0 if d["right"] is not None else 0.0
        return lm

    def raw(self):
        """The same detector returning plain dicts, for tools/arm_copy_test.py."""
        outer = self

        class Raw:
            name = "arm"

            def __call__(self, bgr, t_ns):
                return outer.detect(bgr, t_ns)

            def close(self):
                outer.close()
        return Raw()


def make_backend(name: str):
    if name == "arm":
        return ArmBackend()
    if name == "brain":
        return HandBackend()
    if name == "hand":
        return HandBackend()
    if name == "holistic":
        return HolisticBackend()
    if name.startswith("posehand"):
        parts = name.split("-")  # posehand[-lite|-full][-nocrop]
        model = "full" if "full" in parts else "lite"
        return PoseHandBackend(pose_model=model, crop="nocrop" not in parts)
    raise ValueError(f"unknown backend {name!r} (holistic, posehand-lite, posehand-full, ...-nocrop)")
