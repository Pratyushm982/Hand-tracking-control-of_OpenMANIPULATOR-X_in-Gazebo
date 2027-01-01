"""Load and validate teleop.yaml into dataclasses. Missing keys keep the defaults below."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "config" / "teleop.yaml"


@dataclass
class FilterConfig:
    pos_mincutoff: float = 1.0
    pos_beta: float = 2.0
    pitch_mincutoff: float = 0.8
    pitch_beta: float = 0.5
    dcutoff: float = 1.0
    median_n: int = 1          # median over the last n target samples before One Euro (1 = off)
    deadband: float = 0.0      # m; target only moves once the filtered value is this far away


@dataclass
class MappingConfig:
    neutral: list[float] = field(default_factory=lambda: [0.35, 0.0, -0.15])
    centre: list[float] = field(default_factory=lambda: [0.20, 0.0, 0.12])
    gain: list[float] = field(default_factory=lambda: [0.40, 0.45, 0.40])
    gain_neg: list[float] | None = None   # gain for reach below neutral (None = same as gain)
    pitch_min: float = 0.0
    pitch_max: float = 1.5708
    hand_pitch_flat: float = 0.0          # hand pitch (rad) that maps to pitch_min (calibrated)
    hand_pitch_down: float = 1.5708       # hand pitch (rad) that maps to pitch_max (calibrated)
    # "direct" = hand moves the gripper in 3D, pointing down (default, D42); "planar" = table
    # control + assisted grab (D41); "copy" = 3D copying with hand-tilt pitch (Phase 6)
    mode: str = "brain"
    planar_person_z: list[float] = field(default_factory=lambda: [-0.10, 0.45])  # hand low..high
    planar_robot_x: list[float] = field(default_factory=lambda: [0.06, 0.22])    # -> near..far
    planar_person_y: list[float] = field(default_factory=lambda: [-0.40, 0.20])  # hand right..left
    planar_robot_y: list[float] = field(default_factory=lambda: [-0.21, 0.19])   # -> right..left


@dataclass
class AssistConfig:
    hover_z: float = 0.09       # tool height while moving (m); clears the cubes and bowl wall
    grasp_z: float = 0.028      # tool height when closing on a 30 mm cube (Phase 4)
    z_speed: float = 0.06       # m/s, lowering and lifting
    settle_wait: float = 0.3    # s at grasp height before closing
    close_wait: float = 0.9     # s for the fingers to close before lifting
    release_wait: float = 0.5   # s after opening before moving on


@dataclass
class WorkspaceConfig:
    x: list[float] = field(default_factory=lambda: [0.05, 0.34])
    y: list[float] = field(default_factory=lambda: [-0.30, 0.30])
    z: list[float] = field(default_factory=lambda: [0.01, 0.32])
    r_min: float = 0.08
    r_max: float = 0.36


@dataclass
class GripperConfig:
    open_ratio: float = 0.9
    closed_ratio: float = 0.15
    snap_on: float = 0.85
    snap_off: float = 0.65
    pos_open: float = 0.019
    pos_closed: float = -0.010


@dataclass
class HandConfig:
    """Hand-follow mode (D43, teleop_core.hand). Hand reach = (ln hand size, left, up)."""
    centre: list[float] = field(default_factory=lambda: [0.13, 0.0, 0.06])
    gain: list[float] = field(default_factory=lambda: [0.20, 0.35, 0.16])
    x: list[float] = field(default_factory=lambda: [0.05, 0.20])
    y: list[float] = field(default_factory=lambda: [-0.19, 0.18])
    z: list[float] = field(default_factory=lambda: [0.028, 0.09])
    r_max: float = 0.184            # from joint1: reachable with the gripper pointing down
    speed: float = 0.12             # m/s, top speed of the tool
    grab_speed: float = 0.04        # m/s while lining up, lowering and lifting (slower: no slip)
    carry_speed: float = 0.06       # m/s with a cube in the fingers
    lock_enter: float = 0.008       # m: still if it stays this close...
    lock_hold_s: float = 0.35       # ...for this long
    lock_exit: float = 0.018        # m: moving again beyond this
    depth_weight: float = 0.5       # forward/back is the noisy axis
    release_s: float = 0.35         # s the hand must read open to cancel a grab or drop
    snap_radius: float = 0.04       # m: a pinch this close to a cube grabs that cube
    hover_z: float = 0.09
    grasp_z: float = 0.028
    settle_wait: float = 0.3
    close_wait: float = 0.9

    def workspace(self) -> "WorkspaceConfig":
        return WorkspaceConfig(x=self.x, y=self.y, z=self.z, r_min=0.065, r_max=self.r_max)


@dataclass
class BrainConfig:
    """Brain mode (D46, teleop_core.brain). Lengths in m, hand box in image heights."""
    box_centre: list[float] = field(default_factory=lambda: [0.0, 0.0])
    box_half: list[float] = field(default_factory=lambda: [0.34, 0.20])   # small hand movements are enough
    x: list[float] = field(default_factory=lambda: [0.02, 0.25])
    y: list[float] = field(default_factory=lambda: [-0.22, 0.22])
    r: list[float] = field(default_factory=lambda: [0.08, 0.25])          # from joint1
    hover_z: float = 0.10
    grasp_z: float = 0.028
    speed: float = 0.16             # m/s following the hand
    carry_speed: float = 0.10
    down_speed: float = 0.08
    lift_speed: float = 0.06
    lookahead: float = 0.25         # s of hand motion ahead, for guessing the cube
    intent_radius: float = 0.08     # a cube is meant only within this distance
    stick: float = 0.015            # bonus of the present target, so it does not flicker
    switch_s: float = 0.15          # s another cube must be the better guess before switching
    pull_near: float = 0.03         # fully onto the cube within this...
    pull_far: float = 0.07          # ...not at all beyond this
    close_hold_s: float = 0.12
    open_hold_s: float = 0.30
    fist_on: float = 1.15           # fingertips-to-wrist / palm length: fist ~0.8, open ~1.75
    open_on: float = 1.40
    pinch_on: float = 0.35          # thumb-index gap / palm width
    pinch_off: float = 0.60
    settle_s: float = 0.25
    grip_s: float = 0.8
    release_s: float = 0.5
    held_z: float = 0.045           # a cube above this after the lift is in the fingers
    pos_closed: float = -0.007
    bowl: list[float] = field(default_factory=lambda: [0.06, -0.17])      # pick_place.sdf
    bowl_radius: float = 0.065
    bowl_z: float = 0.062
    bowl_slots: list[float] = field(default_factory=lambda: [0.0, 0.038, -0.038])   # radial offsets; the freest one is used


@dataclass
class ArmCopyConfig:
    """Arm-copy mode (D44, teleop_core.armcopy). Curves are [human deg, robot deg] points, set from
    the user's recorded range (data/arm_test, 2027-01-01): about 1:1 in the middle, steeper outside."""
    shoulder: list = field(default_factory=lambda: [[-40, 75], [-25, 32], [5, 2], [30, -50]])
    elbow: list = field(default_factory=lambda: [[0, 50], [20, 12], [90, -48], [130, -80]])
    wrist: list = field(default_factory=lambda: [[-30, 110], [0, 90], [30, 65], [90, -25]])
    median_n: int = 5
    mincutoff: float = 1.0          # Hz
    beta: float = 0.05              # Hz per deg/s
    deadband_deg: float = 1.5       # human degrees of jitter that move nothing
    base_gain_deg: float = 75.0     # robot degrees per shoulder width of left-hand travel
    base_deadband: float = 0.04     # shoulder widths
    base_beta: float = 2.0
    base_limits_deg: list[float] = field(default_factory=lambda: [-120.0, 120.0])
    fist_on: float = 1.15           # left fingertips-to-wrist / palm: below = fist (~0.8)
    fist_off: float = 1.45          # above = open (~1.75)
    fist_hold_s: float = 0.12
    pos_closed: float = -0.007      # m; a 30 mm cube is touched at -0.006, squeezing deeper pushes it out
    pinch_open: float = 1.1         # thumb-index gap / palm WIDTH (wrist bending barely moves it)
    pinch_closed: float = 0.35
    snap_on: float = 0.75
    snap_off: float = 0.45
    release_s: float = 0.25
    z_min: float = 0.026            # m, lowest gripper point: grasp height of a cube on the table
    wrist_z_min: float = 0.05       # m, lowest joint4
    r_min: float = 0.07             # m from the base axis, while lower than base_top
    base_top: float = 0.20
    carry_scale: float = 0.35       # joint speed limit factor with the gripper shut (friction grip)


@dataclass
class SafetyConfig:
    vmax: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0])
    amax: list[float] = field(default_factory=lambda: [2.5, 2.5, 2.5, 2.5])
    gripper_vmax: float = 0.05
    gripper_amax: float = 0.5
    dropout_s: float = 0.15
    reengage_frames: int = 5
    min_pose_conf: float = 0.5
    min_hand_conf: float = 0.5
    max_ik_jump: float = 0.6


@dataclass
class TeleopConfig:
    rate_hz: float = 50.0
    filter: FilterConfig = field(default_factory=FilterConfig)
    mapping: MappingConfig = field(default_factory=MappingConfig)
    workspace: WorkspaceConfig = field(default_factory=WorkspaceConfig)
    gripper: GripperConfig = field(default_factory=GripperConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    assist: AssistConfig = field(default_factory=AssistConfig)
    hand: HandConfig = field(default_factory=HandConfig)
    arm: ArmCopyConfig = field(default_factory=ArmCopyConfig)
    brain: BrainConfig = field(default_factory=BrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


_SECTIONS = {"filter": FilterConfig, "mapping": MappingConfig, "workspace": WorkspaceConfig,
             "gripper": GripperConfig, "safety": SafetyConfig, "assist": AssistConfig,
             "hand": HandConfig, "arm": ArmCopyConfig, "brain": BrainConfig}


def _build(cls, data: dict, where: str):
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {sorted(unknown)}")
    return cls(**data)


def from_dict(data: dict | None) -> TeleopConfig:
    data = dict(data or {})
    kwargs: dict[str, Any] = {}
    for key, cls in _SECTIONS.items():
        kwargs[key] = _build(cls, data.pop(key, None) or {}, key)
    unknown = set(data) - {"rate_hz"}
    if unknown:
        raise ValueError(f"top level: unknown key(s) {sorted(unknown)}")
    if "rate_hz" in data:
        kwargs["rate_hz"] = float(data["rate_hz"])
    cfg = TeleopConfig(**kwargs)
    validate(cfg)
    return cfg


def load_config(path: str | Path | None = None) -> TeleopConfig:
    p = Path(path) if path else DEFAULT_PATH
    with open(p, encoding="utf-8") as f:
        return from_dict(yaml.safe_load(f))


def validate(cfg: TeleopConfig) -> None:
    def need(cond: bool, msg: str):
        if not cond:
            raise ValueError(msg)

    need(cfg.rate_hz > 0, "rate_hz must be > 0")
    m, w, g, s = cfg.mapping, cfg.workspace, cfg.gripper, cfg.safety
    for name in ("neutral", "centre", "gain"):
        need(len(getattr(m, name)) == 3, f"mapping.{name} needs 3 values")
    need(m.gain_neg is None or len(m.gain_neg) == 3, "mapping.gain_neg needs 3 values")
    need(abs(m.hand_pitch_down - m.hand_pitch_flat) > 0.1, "mapping.hand_pitch_flat/down too close")
    need(m.pitch_min <= m.pitch_max, "mapping.pitch_min > pitch_max")
    need(m.mode in ("brain", "arm", "hand", "direct", "planar", "copy"),
         "mapping.mode must be brain, arm, hand, direct, planar or copy")
    ac = cfg.arm
    for name in ("shoulder", "elbow", "wrist"):
        xs = [p[0] for p in getattr(ac, name)]
        need(len(xs) >= 2 and all(a < b for a, b in zip(xs, xs[1:])), f"arm.{name}: human degrees must increase")
    need(ac.fist_on < ac.fist_off and ac.pinch_closed < ac.pinch_open, "arm: fist/pinch thresholds")
    need(0 < ac.carry_scale <= 1, "arm.carry_scale must be in (0, 1]")
    h = cfg.hand
    need(0 < h.lock_enter < h.lock_exit and h.speed > 0, "hand: lock_enter < lock_exit, speed > 0")
    need(0 < h.grasp_z < h.hover_z, "hand needs 0 < grasp_z < hover_z")
    for name in ("planar_person_z", "planar_robot_x", "planar_person_y", "planar_robot_y"):
        v = getattr(m, name)
        need(len(v) == 2 and v[0] < v[1], f"mapping.{name} must be [low, high]")
    a = cfg.assist
    need(0 < a.grasp_z < a.hover_z, "assist needs 0 < grasp_z < hover_z")
    need(a.z_speed > 0 and min(a.settle_wait, a.close_wait, a.release_wait) >= 0, "assist speed/waits")
    for name in ("x", "y", "z"):
        lo, hi = getattr(w, name)
        need(lo < hi, f"workspace.{name} must be [low, high]")
    need(0 <= w.r_min < w.r_max, "workspace r_min/r_max")
    need(g.open_ratio > g.closed_ratio > 0, "gripper.open_ratio must be > closed_ratio > 0")
    need(0 < g.snap_off < g.snap_on <= 1, "gripper needs 0 < snap_off < snap_on <= 1")
    need(len(s.vmax) == 4 and len(s.amax) == 4, "safety.vmax/amax need 4 values")
    need(all(v > 0 for v in s.vmax + s.amax), "safety limits must be > 0")
    need(s.gripper_vmax > 0 and s.gripper_amax > 0, "gripper limits must be > 0")
    need(s.dropout_s > 0 and s.reengage_frames >= 1, "safety dropout/reengage")
    f = cfg.filter
    need(int(f.median_n) >= 1, "filter.median_n must be >= 1")
    need(f.deadband >= 0, "filter.deadband must be >= 0")
    for v in vars(cfg.filter).values():
        need(v >= 0, "filter values must be >= 0")
