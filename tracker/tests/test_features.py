"""Features from synthetic landmark sets (no camera, no MediaPipe)."""

import math

import numpy as np
import pytest

from hand_tracker.features import (H_INDEX_TIP, H_MIDDLE_MCP, H_THUMB_TIP, H_WRIST, R_ELBOW,
                                   R_SHOULDER, R_WRIST, FeatureExtractor, Landmarks, palm_pitch,
                                   pinch_ratio, to_person)


def hand(direction, pinch_gap=0.08, palm=0.09):
    """21 hand world landmarks: wrist at 0, middle MCP `palm` m along `direction` (MediaPipe axes)."""
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    h = np.zeros((21, 3))
    h[H_MIDDLE_MCP] = palm * d
    side = np.cross(d, [0, 0, 1.0]) if abs(d[2]) < 0.9 else np.cross(d, [0, 1.0, 0])
    side /= np.linalg.norm(side)
    tips = 1.6 * palm * d
    h[H_THUMB_TIP] = tips + side * pinch_gap / 2
    h[H_INDEX_TIP] = tips - side * pinch_gap / 2
    return h


def arm(wrist_mp, vis=0.9):
    """33 pose world landmarks: right shoulder at the origin, elbow halfway to the wrist."""
    p = np.zeros((33, 3))
    w = np.asarray(wrist_mp, float)
    p[R_SHOULDER] = 0.0
    p[R_ELBOW] = w / 2 + np.array([0.0, 0.05, 0.0])
    p[R_WRIST] = w
    img = np.full((33, 2), 0.5)
    img[R_WRIST] = (0.6, 0.5)
    return p, img, np.full(33, vis)


def frame(wrist_mp=(0, 0, -0.5), hand_dir=(0, 0, -1), vis=0.9, pinch_gap=0.08, hand_img_at=(0.6, 0.5)):
    pw, pi, pv = arm(wrist_mp, vis)
    himg = np.tile(np.asarray(hand_img_at, float), (21, 1))
    return Landmarks(pose_world=pw, pose_img=pi, pose_vis=pv, hand_world=hand(hand_dir, pinch_gap),
                     hand_img=himg, hand_score=0.95)


def test_person_frame_axes():
    # MediaPipe: x image-right (= person's left), y down, z away from the camera
    assert np.allclose(to_person([0, 0, -1]), [1, 0, 0])   # towards the camera = forward
    assert np.allclose(to_person([1, 0, 0]), [0, 1, 0])    # image right = person's left
    assert np.allclose(to_person([0, -1, 0]), [0, 0, 1])   # image up = up


def test_flat_hand_pitch_zero():
    assert palm_pitch(hand((0, 0, -1))) == pytest.approx(0.0, abs=1e-9)


def test_hand_down_pitch_half_pi():
    assert palm_pitch(hand((0, 1, 0))) == pytest.approx(math.pi / 2, abs=1e-9)


def test_hand_tilted_pitch():
    assert palm_pitch(hand((0, 1, -1))) == pytest.approx(math.pi / 4, abs=1e-9)
    assert palm_pitch(hand((0, -1, -1))) == pytest.approx(-math.pi / 4, abs=1e-9)


def test_pinch_closed_small_while_tilted():
    for d in ((0, 0, -1), (0, 1, -1), (0, 1, 0), (0.5, 1, -0.3)):
        closed = pinch_ratio(hand(d, pinch_gap=0.008))
        opened = pinch_ratio(hand(d, pinch_gap=0.09))
        assert closed < 0.15 < 0.9 < opened
        # pinching does not move the pitch: it only uses wrist and middle MCP
        assert palm_pitch(hand(d, 0.008)) == pytest.approx(palm_pitch(hand(d, 0.09)))


def test_reach_normalised_by_arm_length():
    fx = FeatureExtractor()
    f = fx(frame(wrist_mp=(0, 0, -0.5)))
    assert f.valid, f.reason
    L = 2 * math.hypot(0.25, 0.05)
    assert f.arm_length == pytest.approx(L)
    assert np.allclose(f.reach, [0.5 / L, 0, 0])
    f = FeatureExtractor(arm_length=0.5)(frame(wrist_mp=(0.2, -0.3, 0)))
    assert np.allclose(f.reach, [0.0, 0.4, 0.6])  # left 0.2 m, up 0.3 m over L = 0.5


def test_reach_independent_of_distance_scale():
    a = FeatureExtractor()(frame(wrist_mp=(0.1, -0.2, -0.3)))
    b_lm = frame(wrist_mp=(0.1, -0.2, -0.3))
    b_lm.pose_world = b_lm.pose_world * 1.3  # a bigger (or closer-estimated) person
    b = FeatureExtractor()(b_lm)
    assert np.allclose(a.reach, b.reach)


def test_invalid_when_arm_not_visible():
    f = FeatureExtractor()(frame(vis=0.2))
    assert not f.valid and "arm" in f.reason


def test_invalid_without_hand():
    lm = frame()
    lm.hand_world = lm.hand_img = None
    f = FeatureExtractor()(lm)
    assert not f.valid and f.reason == "no hand" and f.hand_conf == 0.0
    # D41: the arm alone still moves the robot in table control
    assert f.pos_valid and not f.hand_ok


def test_pos_and_hand_valid_together():
    f = FeatureExtractor()(frame())
    assert f.valid and f.pos_valid and f.hand_ok
    f = FeatureExtractor()(frame(vis=0.2))
    assert not f.pos_valid


def test_invalid_when_hand_is_not_at_the_right_wrist():
    f = FeatureExtractor()(frame(hand_img_at=(0.2, 0.5)))
    assert not f.valid and "right hand" in f.reason
    assert f.pos_valid and not f.hand_ok


def test_invalid_without_pose():
    f = FeatureExtractor()(Landmarks())
    assert not f.valid and f.reason == "no pose"


def test_running_arm_length_is_a_median():
    fx = FeatureExtractor()
    for _ in range(10):
        fx(frame(wrist_mp=(0, 0, -0.5)))
    outlier = frame(wrist_mp=(0, 0, -0.5))
    outlier.pose_world = outlier.pose_world * 3
    fx(outlier)
    assert fx.arm_length() == pytest.approx(2 * math.hypot(0.25, 0.05))


def test_hand_only_axes():
    from hand_tracker.features import hand_only

    def at(cx, cy, scale=1.0):
        img = np.tile([cx, cy], (21, 1)).astype(float)
        img[0] = [cx, cy + 0.1 * scale]
        img[9] = [cx, cy - 0.1 * scale]
        return hand_only(Landmarks(hand_img=img, hand_world=hand((0, 0, -1)), hand_score=0.9,
                                   image_aspect=16 / 9))

    mid = at(0.5, 0.5)
    assert mid.valid and abs(mid.reach[1]) < 1e-9 and abs(mid.reach[2]) < 1e-9
    assert at(0.8, 0.5).reach[1] > 0          # image right = the person's left
    assert at(0.5, 0.2).reach[2] > 0          # higher in the image = up
    assert at(0.5, 0.5, 1.5).reach[0] > mid.reach[0]      # bigger hand = forward
    assert not hand_only(Landmarks()).valid
