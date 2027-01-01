"""Wire format between the Windows tracker and the ROS bridge: UDP datagrams of compact JSON.

HandFrame (v1), one per processed camera frame (plan §6.3):
    {"v":1, "arm_id":"a1", "frame_id":int, "t_capture_ns":int, "t_landmarks_ns":int,
     "t_send_ns":int, "valid":bool, "pose_conf":float, "hand_conf":float,
     "reach":[x,y,z], "pitch":float, "pinch":float, "keys":[...], "raw":{...}}
All times are the sender's clock in ns (time.time_ns on Windows). `reach` is in the person frame
(x towards the camera, y the person's left, z up), normalised by arm length.

Clock sync (bridge <-> tracker), NTP-style:
    request  {"type":"sync", "t0":ns}              (bridge clock)
    reply    {"type":"sync_reply", "t0":ns, "t1":ns, "t2":ns}   (t1 receive, t2 send: tracker clock)
The bridge stamps t3 on arrival. offset = ((t1 - t0) + (t2 - t3)) / 2 = tracker clock - bridge
clock; the sample with the smallest round trip (t3 - t0) - (t2 - t1) is the most trustworthy.

Robot status (bridge -> tracker, ~10 Hz, for the tracker's top-down map; Phase 7):
    {"type":"status", "arm_id":"a1", "state":"TRACKING", "ee":[x,y,z] (m, arm base frame),
     "grip":0..1 (1 = open), "clipped":bool, "cubes":{"red_cube":[x,y,z],...},
     "trial":int, "trial_s":float, "in_bowl":bool, "assist":phase, "hint":str}

D41: a HandFrame is `valid` when the arm (pose) is seen; `hand_ok` says whether the hand was seen
too (pitch/pinch are 0 and must be ignored when it is false). Older senders omit it (= true).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Union

VERSION = 1
MAX_DATAGRAM = 4096


class ProtocolError(ValueError):
    pass


@dataclass
class HandFrame:
    arm_id: str
    frame_id: int
    t_capture_ns: int
    t_landmarks_ns: int
    t_send_ns: int
    valid: bool
    pose_conf: float
    hand_conf: float
    reach: list[float]
    pitch: float
    pinch: float
    keys: list[str] = field(default_factory=list)
    raw: dict = field(default_factory=dict)
    hand_ok: bool = True   # D41: valid = arm (pose) seen; hand_ok = hand seen, pitch/pinch usable
    arm: dict = field(default_factory=dict)  # D44 arm-copy: shoulder/elbow/wrist deg, pinch, left_x, left_open
    v: int = VERSION

    def encode(self) -> bytes:
        d = asdict(self)
        if not d["arm"]:
            del d["arm"]
        d["reach"] = [float(x) for x in self.reach]
        if not d["raw"]:
            del d["raw"]
        data = json.dumps(d, separators=(",", ":"), allow_nan=False).encode()
        if len(data) > MAX_DATAGRAM:
            raise ProtocolError(f"HandFrame too large ({len(data)} bytes)")
        return data


@dataclass
class SyncRequest:
    t0: int

    def encode(self) -> bytes:
        return json.dumps({"type": "sync", "t0": self.t0}, separators=(",", ":")).encode()


@dataclass
class SyncReply:
    t0: int
    t1: int
    t2: int

    def encode(self) -> bytes:
        return json.dumps({"type": "sync_reply", "t0": self.t0, "t1": self.t1, "t2": self.t2},
                          separators=(",", ":")).encode()


@dataclass
class Status:
    arm_id: str
    state: str
    ee: list
    grip: float
    clipped: bool = False
    cubes: dict = field(default_factory=dict)
    trial: int = 0
    trial_s: float = 0.0
    in_bowl: bool = False
    assist: str = ""      # grab-assistant phase (D41), "" in copy mode
    hint: str = ""        # what to do next, shown in the tracker window
    target: str = ""      # brain mode (D46): what the robot thinks is meant
    q: list = field(default_factory=list)  # measured arm joints (rad), for the side-view drawing
    trial_label: str = ""  # "TRY 3/10" during a set of tries (teleop_core.trials)

    def encode(self) -> bytes:
        d = {"type": "status", **asdict(self)}
        return json.dumps(d, separators=(",", ":")).encode()


Message = Union[HandFrame, SyncRequest, SyncReply, Status]


def _num(d: dict, k: str, kind=float):
    v = d.get(k)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ProtocolError(f"field {k!r} must be a number")
    if kind is int:
        if isinstance(v, float) and not v.is_integer():
            raise ProtocolError(f"field {k!r} must be an integer")
        return int(v)
    v = float(v)
    if not math.isfinite(v):
        raise ProtocolError(f"field {k!r} must be finite")
    return v


def decode(data: bytes) -> Message:
    """Decode one datagram. Raises ProtocolError for anything malformed or of another version."""
    try:
        d = json.loads(data)
    except (ValueError, UnicodeDecodeError) as e:
        raise ProtocolError(f"not JSON: {e}") from None
    if not isinstance(d, dict):
        raise ProtocolError("message must be a JSON object")
    kind = d.get("type")
    if kind == "sync":
        return SyncRequest(_num(d, "t0", int))
    if kind == "sync_reply":
        return SyncReply(_num(d, "t0", int), _num(d, "t1", int), _num(d, "t2", int))
    if kind == "status":
        ee = d.get("ee")
        if not (isinstance(ee, list) and len(ee) == 3):
            raise ProtocolError("status ee must be 3 numbers")
        cubes = d.get("cubes", {})
        if not isinstance(cubes, dict):
            raise ProtocolError("status cubes must be an object")
        return Status(arm_id=str(d.get("arm_id", "")), state=str(d.get("state", "")),
                      ee=[_num({"v": x}, "v") for x in ee], grip=_num(d, "grip"),
                      clipped=bool(d.get("clipped", False)),
                      cubes={str(k): [float(x) for x in v] for k, v in cubes.items()
                             if isinstance(v, list) and len(v) == 3},
                      trial=int(d.get("trial", 0)), trial_s=float(d.get("trial_s", 0.0)),
                      in_bowl=bool(d.get("in_bowl", False)),
                      assist=str(d.get("assist", "")), hint=str(d.get("hint", "")), target=str(d.get("target", "")),
                   trial_label=str(d.get("trial_label", "")),
                      q=[_num({"v": x}, "v") for x in d.get("q", [])])
    if kind is not None:
        raise ProtocolError(f"unknown message type {kind!r}")
    if d.get("v") != VERSION:
        raise ProtocolError(f"unsupported HandFrame version {d.get('v')!r}")
    reach = d.get("reach")
    if not (isinstance(reach, list) and len(reach) == 3):
        raise ProtocolError("reach must be a list of 3 numbers")
    reach = [_num({"r": x}, "r") for x in reach]
    arm_id = d.get("arm_id")
    if not isinstance(arm_id, str) or not arm_id:
        raise ProtocolError("arm_id must be a non-empty string")
    keys = d.get("keys", [])
    if not (isinstance(keys, list) and all(isinstance(k, str) for k in keys)):
        raise ProtocolError("keys must be a list of strings")
    if not isinstance(d.get("valid"), bool):
        raise ProtocolError("valid must be true/false")
    raw = d.get("raw", {})
    arm = d.get("arm", {})
    if not isinstance(arm, dict):
        raise ProtocolError("arm must be an object")
    arm = {str(k): _num(arm, k) for k in arm}
    return HandFrame(
        arm_id=arm_id, frame_id=_num(d, "frame_id", int), t_capture_ns=_num(d, "t_capture_ns", int),
        t_landmarks_ns=_num(d, "t_landmarks_ns", int), t_send_ns=_num(d, "t_send_ns", int),
        valid=d["valid"], pose_conf=_num(d, "pose_conf"), hand_conf=_num(d, "hand_conf"),
        reach=reach, pitch=_num(d, "pitch"), pinch=_num(d, "pinch"), keys=list(keys),
        raw=raw if isinstance(raw, dict) else {}, hand_ok=bool(d.get("hand_ok", True)), arm=arm, v=VERSION)


def sync_sample(reply: SyncReply, t3: int) -> tuple[float, float]:
    """(offset_ns, round_trip_ns) for one sync exchange; offset = tracker clock - bridge clock."""
    offset = ((reply.t1 - reply.t0) + (reply.t2 - t3)) / 2.0
    rtt = (t3 - reply.t0) - (reply.t2 - reply.t1)
    return offset, rtt


def best_offset(samples: list[tuple[float, float]]) -> float:
    """Offset from the minimum-round-trip sample."""
    if not samples:
        raise ValueError("no sync samples")
    return min(samples, key=lambda s: s[1])[0]
