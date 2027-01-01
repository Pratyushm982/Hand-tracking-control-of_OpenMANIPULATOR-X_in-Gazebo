"""Teleop node: HandFrames -> arm and gripper commands at a fixed rate (Phase 6).

mapping.mode brain (D46, default): the hand points at the table picture, teleop_core.brain guesses the
cube, leans onto it, and grabs / places it by itself when the hand closes / opens. Tracker key g =
robot help on/off. It finishes a grab it has started even if the hand is lost (not on hold).
mapping.mode arm (D44): the person's joint angles -> teleop_core.armcopy -> joint targets
(left fist = freeze, pinch = gripper, no assisted grab). The other modes below stay selectable.

Every tick (50 Hz, wall clock, main thread; the ROS executor runs in a background thread, D30):
    newest HandFrame -> state machine (IDLE / ENGAGING / TRACKING / HOLD)
    TRACKING, mapping.mode direct (D42, default): reach -> xyz -> same filters -> workspace clip +
              IK pointing down (tilting only if needed); pinch -> gripper. Tracker key g toggles
              the grab assistant on the same left/right and forward/back mapping.
    TRACKING, mapping.mode planar (D41): reach -> table (x, y) -> median -> One Euro
              -> deadband -> grab assistant (hover / pinch = lower, close, lift / open = drop;
              teleop_core.assist) -> workspace clip + IK (pointing down) -> joint target
    TRACKING, mapping.mode copy (Phase 6): mapping (reach -> xyz, hand tilt -> pitch) -> median -> One Euro (capture time)
              -> deadband
              -> workspace clip + IK (seeded, branch flips refused) -> joint target
              pinch -> gripper target
    HOLD:     the command freezes where it is (no motion, gripper unchanged)
    always:   follower (speed + acceleration limits) -> arm_commander -> JTC / gripper action
and one JSONL record per tick (teleop_core.session_log) under data/sessions/.

Tracker keys: "hold" (space, toggle) holds the arm; "home:<n>" (h) drives it home and waits for
re-engagement; "reset:<n>" (r) puts the cubes back and starts a new trial (Phase 7). A Status
message goes back to the tracker at 10 Hz for its top-down map. `calibration:=<user>` loads
data/calibration/<user>.json (teleop_core.calibration). All maths lives in teleop_core.

    ros2 launch openx_hand_teleop teleop.launch.py calibration:=me session_tag:=phase7
"""

from __future__ import annotations

import math
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from tf2_msgs.msg import TFMessage

from teleop_core import calibration as CAL
from teleop_core.armcopy import ArmCopy
from teleop_core.brain import Brain, solve
from teleop_core.assist import HINT, GrabAssist, Phase, PlanarMapper
from teleop_core import kinematics as K
from teleop_core.config import MappingConfig, load_config
from teleop_core.filters import Deadband, MedianWindow, OneEuroFilter, OneEuroVector
from teleop_core.gripper import PinchGripper
from teleop_core.hand import HINT as HAND_HINT
from teleop_core.hand import SnapGrab, StillLock
from teleop_core.mapping import ArmMapper
from teleop_core.protocol import Status
from teleop_core.safety import EngageStateMachine, Follower, State
from teleop_core.session_log import SessionLogger
from teleop_core.trials import Step, Trials
from teleop_core.workspace import Workspace

from .arm_commander import ArmCommander
from .scripted_pick import BOWL_INNER_HALF, BOWL_XY, CUBES
from .udp_bridge_node import UdpBridge, steady_ns


def _repo_root() -> Path:
    # symlink-install: this file resolves to <repo>/ros_ws/src/openx_hand_teleop/openx_hand_teleop/
    p = Path(__file__).resolve()
    return p.parents[4] if len(p.parents) > 4 and (p.parents[4] / 'teleop_core').is_dir() else Path.cwd()


def _git_hash(root: Path) -> str | None:
    try:
        r = subprocess.run(['git', '-C', str(root), 'rev-parse', '--short', 'HEAD'],
                           capture_output=True, text=True, timeout=3)
        return r.stdout.strip() or None
    except Exception:
        return None


class TeleopNode(Node):
    def __init__(self):
        super().__init__('teleop', parameter_overrides=[Parameter('use_sim_time', value=True)])
        p = self.declare_parameter
        root = _repo_root()
        cfg_path = p('teleop_config', '').value or None
        self.cfg = load_config(cfg_path)
        self.calibration = None
        cal = p('calibration', '').value
        if cal:
            cal_path = Path(cal) if cal.endswith('.json') else root / 'data' / 'calibration' / f'{cal}.json'
            self.calibration = CAL.load(cal_path)
            CAL.apply(self.cfg, self.calibration)
            self.get_logger().info(f'calibration {cal_path}: neutral {self.cfg.mapping.neutral} '
                                   f'gain {self.cfg.mapping.gain} gain_neg {self.cfg.mapping.gain_neg}')
        self.world = p('world', 'pick_place').value
        self.port = int(p('udp_port', 5005).value)
        # trials:=10 practice:=2 = a self-running set of timed tries, logged to data/trials (Phase 8)
        n, warm = int(p('trials', 0).value), int(p('practice', 2).value)
        self.trials = Trials(n, warm) if n > 0 else None
        self.help_on = bool(p('help', True).value)
        self.log_dir = p('log_dir', '').value or str(root / 'data' / ('trials' if n > 0 else 'sessions'))
        self.tag = p('session_tag', 'session').value
        self.logging = bool(p('log', True).value)
        # Test aid until Phase 7 calibration: the reach at the first engagement maps to the
        # workspace centre (the sim is headless, so the user cannot see where the arm is).
        self.neutral_on_engage = bool(p('neutral_on_engage', False).value) and self.calibration is None
        self.cmd = ArmCommander(self)          # declares arm_id, joint names, topics, rate
        self.arm_id = self.cmd.arm_id
        self.root = root

        c = self.cfg
        self.mapper = ArmMapper(c.mapping)
        self.planar = c.mapping.mode == 'planar'
        self.direct = c.mapping.mode == 'direct'
        self.assist_on = self.planar          # direct: toggled by the tracker's g key
        self.hand_mode = c.mapping.mode == 'hand'
        self.arm_mode = c.mapping.mode == 'arm'
        self.copy = ArmCopy(c.arm, c.gripper)
        self.brain_mode = c.mapping.mode == 'brain'
        self.brain = Brain(c.brain, c.gripper.pos_open, c.brain.pos_closed)
        self.brain.assist = self.help_on
        self.brain_lock = StillLock(0.006, 0.012, 0.3)
        self._pointer, self._closed, self._pointer_t = None, None, 0.0
        h = c.hand
        self.hand_map = ArmMapper(MappingConfig(neutral=[0.0, 0.0, 0.0], centre=h.centre, gain=h.gain))
        self.hand_ws = Workspace(h.workspace(), centre=h.centre)
        self.lock = StillLock(h.lock_enter, h.lock_exit, h.lock_hold_s, (h.depth_weight, 1.0, 1.0))
        self.snap = SnapGrab(h, c.gripper.pos_open, c.gripper.pos_closed)
        self._hand_target = None
        self._depth_set = False
        self.planar_map = PlanarMapper(c.mapping)
        self.assist = GrabAssist(c.assist, c.gripper.pos_open, c.gripper.pos_closed,
                                 xy0=c.mapping.centre[:2])
        self._xy = None       # latest filtered table position from the hand (planar)
        self._grab = None     # latest pinch intent: True pinched, False open, None hand not seen
        self.workspace = Workspace(c.workspace, centre=c.mapping.centre)
        self.gripper_map = PinchGripper(c.gripper)
        self.pos_filter = OneEuroVector(3, c.filter.pos_mincutoff, c.filter.pos_beta, c.filter.dcutoff)
        self.pitch_filter = OneEuroFilter(c.filter.pitch_mincutoff, c.filter.pitch_beta, c.filter.dcutoff)
        self.median = MedianWindow(c.filter.median_n)
        self.deadband = Deadband(c.filter.deadband)
        s = c.safety
        self.sm = EngageStateMachine(s.dropout_s, s.reengage_frames, s.min_pose_conf, s.min_hand_conf)
        self.cubes: dict[str, list[float]] = {}
        for name in ('red_cube', 'green_cube', 'blue_cube'):
            self.create_subscription(TFMessage, f'/model/{name}/pose',
                                     lambda m, n=name: self._on_cube(n, m), 10)

    def _hint(self, state: State, homing: bool) -> str:
        if homing:
            return 'going home... show your arm again after'
        own = self.trials.hint() if self.trials else None
        if own:
            return own
        if self.brain_mode:
            if state == State.TRACKING or self.brain.auto:
                return self.brain.hint()
            return 'hold still...' if state == State.ENGAGING else 'show your open hand'
        if self.arm_mode:
            if state == State.ENGAGING:
                return 'hold still...'
            if state != State.TRACKING:
                return 'RIGHT arm out to the side, in view'
            if self.copy.frozen:
                return 'FROZEN: open your LEFT hand to go on'
            return 'holding: OPEN right fingers to drop' if self.copy.grip.snapped else 'PINCH to close.  LEFT fist = freeze'
        if state == State.IDLE:
            return 'show your hand' if self.hand_mode else 'raise your right arm into view'
        if state == State.ENGAGING:
            return 'hold still...'
        if state == State.HOLD:
            return ('show your hand' if self.hand_mode
                    else 'arm lost: show your right arm (or space to resume)')
        if self.hand_mode:
            return HAND_HINT[self.snap.phase]
        if self.direct and not self.assist_on:
            return 'PINCH to grab, open to drop   (g = assisted grab)'
        if not self.assist_on:
            return ''
        if self._grab is None and self.assist.phase in (Phase.HOVER, Phase.CARRY):
            return 'show your hand to pinch / open'
        return HINT[self.assist.phase]

    def in_bowl(self, name: str = 'red_cube') -> bool:
        p = self.cubes.get(name)
        if p is None:
            return False
        byaw = math.atan2(BOWL_XY[1], BOWL_XY[0])
        d = (p[0] - BOWL_XY[0], p[1] - BOWL_XY[1])
        dx = math.cos(byaw) * d[0] + math.sin(byaw) * d[1]
        dy = -math.sin(byaw) * d[0] + math.cos(byaw) * d[1]
        return abs(dx) < BOWL_INNER_HALF[0] and abs(dy) < BOWL_INNER_HALF[1] and p[2] < 0.04

    def cubes_home(self) -> bool:
        return all(n in self.cubes and math.dist(self.cubes[n], xyz) < 0.01 for n, xyz in CUBES.items())

    def reset_cubes(self) -> None:
        """Put the cubes back (Gazebo set_pose service; ~1 s, run in a thread)."""
        for name, (x, y, z) in CUBES.items():
            yaw = math.atan2(y, x)
            req = (f'name: "{name}", position: {{x: {x}, y: {y}, z: {z + 0.002}}}, '
                   f'orientation: {{x: 0, y: 0, z: {math.sin(yaw / 2):.6f}, w: {math.cos(yaw / 2):.6f}}}')
            try:
                subprocess.run(['gz', 'service', '-s', f'/world/{self.world}/set_pose',
                                '--reqtype', 'gz.msgs.Pose', '--reptype', 'gz.msgs.Boolean',
                                '--timeout', '3000', '--req', req], capture_output=True, timeout=10)
            except Exception as e:  # never take the control loop down
                self.get_logger().warn(f'cube reset failed: {e}')

    def _trial_end(self, rec: dict, logger) -> None:
        rec = {**rec, 'help': self.brain.assist, 'arm_id': self.arm_id}
        self.get_logger().info(f'{"try" if rec["counted"] else "practice"} {rec["n"]}: '
                               f'{"SUCCESS" if rec["success"] else "MISS"} {rec["seconds"]:.1f} s ({rec["why"]})')
        if logger is not None:
            logger.event('trial', **rec)

    def _on_cube(self, name: str, msg: TFMessage) -> None:
        if msg.transforms:
            t = msg.transforms[0].transform.translation
            self.cubes[name] = [round(t.x, 4), round(t.y, 4), round(t.z, 4)]

    # ------------------------------------------------------------------ main loop
    def run(self, stop: threading.Event) -> int:
        log = self.get_logger()
        if not self.cmd.wait_ready(30.0):
            log.error('controllers / joint_states not ready after 30 s')
            return 2
        c, s = self.cfg, self.cfg.safety
        dt = 1.0 / c.rate_hz
        q0 = self.cmd.joints()
        g0 = self.cmd.gripper_position() or c.gripper.pos_open
        follower = Follower(s.vmax, s.amax, q0)
        g_follow = Follower([s.gripper_vmax], [s.gripper_amax], [g0])
        q_target = q0.copy()
        g_target = float(g0)
        bridge = UdpBridge(self.port)
        logger = None
        if self.logging:
            path = SessionLogger.new_path(self.log_dir, arm_id=self.arm_id, tag=self.tag)
            logger = SessionLogger(path, meta={
                'tag': self.tag, 'config': c.to_dict(), 'rate_hz': c.rate_hz, 'udp_port': self.port,
                'joint_names': self.cmd.joint_names, 'git': _git_hash(self.root), 'q_start': q0,
                'horizon_s': self.cmd.horizon, 'neutral_on_engage': self.neutral_on_engage,
                'calibration': self.calibration},
                arm_id=self.arm_id)
            log.info(f'session log: {path}')
        log.info(f'teleop {self.arm_id}: waiting for HandFrames on UDP {self.port} '
                 f'(start the tracker on Windows)')

        last_seq = -1
        seen_events: set[str] = set()
        homing = False
        refused = 0
        frames_win, t_status = 0, time.monotonic()
        t0 = steady_ns()
        next_tick = time.monotonic()
        last = {}  # last mapped values for the log
        trial, trial_t0, trial_done_s = 0, None, None
        in_bowl_since = None
        t_status = 0.0
        t_info = time.monotonic()
        clipped_now = False
        try:
            while not stop.is_set() and rclpy.ok():
                now_ns = steady_ns()
                now = now_ns / 1e9
                r = bridge.latest(self.arm_id)
                new = r is not None and r.seq != last_seq and bridge.synced
                f = r.frame if r is not None else None
                if new:
                    last_seq = r.seq
                    frames_win += 1
                    for k in f.keys:
                        if ':' in k and k not in seen_events:
                            seen_events.add(k)
                            if k.startswith('reset:') and self.trials:
                                rec_t = self.trials.press(steady_ns() / 1e9)
                                if rec_t:
                                    self.brain.reset()
                                    self._trial_end(rec_t, logger)
                            elif k.startswith('reset:'):
                                threading.Thread(target=self.reset_cubes, daemon=True).start()
                                self.assist.reset(False, K.fk(follower.cmd)[0][:2])
                                self.snap.reset()
                                self.brain.reset()
                                trial += 1
                                trial_t0, trial_done_s, in_bowl_since = time.monotonic(), None, None
                                log.info(f'trial {trial}: cubes reset, timer started')
                            if k.startswith('assist:') and self.direct:
                                self.assist_on = not self.assist_on
                                if self.assist_on:
                                    self.assist.reset(self.gripper_map.snapped,
                                                      K.fk(follower.cmd)[0][:2])
                                    self._xy, self._grab = None, None
                                log.info(f'assisted grab {"ON" if self.assist_on else "OFF"}')
                            if k.startswith('assist:') and self.brain_mode:
                                self.brain.assist = not self.brain.assist
                                log.info(f'robot help {"ON" if self.brain.assist else "OFF"}')
                            if k.startswith('home:'):
                                homing = True
                                self.sm.force_hold()
                                q_target = np.array(K.HOME)
                                log.info('home requested')
                    # dropout timing uses ARRIVAL time (D38): frames reach WSL 40-125 ms after
                    # capture, so a capture-based 150 ms timeout fired on healthy streams
                    # planar: the arm alone is enough (D41); copy needs the hand too
                    arm_only = self.planar or self.direct or self.hand_mode or self.arm_mode or self.brain_mode
                    ok = f.valid and (arm_only or f.hand_ok)
                    hc = max(f.hand_conf, s.min_hand_conf) if arm_only else f.hand_conf
                    self.sm.on_frame(r.t_arrival_ns / 1e9, ok, f.pose_conf, hc,
                                     hold=('hold' in f.keys) or homing)
                engaged_now = self.sm.just_engaged
                state = self.sm.on_tick(now)
                if engaged_now and self.neutral_on_engage and f is not None and f.valid \
                        and not getattr(self, '_neutral_set', False):
                    self.mapper.set_neutral(f.reach)
                    self._neutral_set = True
                    log.info(f'neutral set from the first engagement: reach {np.round(f.reach, 3)}')
                if engaged_now:
                    self.pos_filter.reset()
                    self.pitch_filter.reset()
                    self.median.reset()
                    self.deadband.reset()

                ik_ok = None
                if engaged_now and self.hand_mode:
                    self.snap.sync(K.fk(follower.cmd)[0])     # start from where the arm is
                    self.lock.reset()
                    self._hand_target = None

                if engaged_now and self.arm_mode:
                    self.copy.sync(follower.cmd, float(g_follow.cmd[0]))

                if engaged_now and self.brain_mode:
                    if not self.brain.auto:
                        self.brain.sync(follower.cmd)
                    self.brain_lock.reset()
                    self._pointer = None
                # a grab or a placing that has begun is the robot's job: a lost hand does not stop it,
                # but hold (space), home and a silent tracker do
                finish = (self.brain_mode and self.brain.auto and state != State.TRACKING and not homing
                          and f is not None and 'hold' not in f.keys
                          and now - r.t_arrival_ns / 1e9 < 1.0)

                if self.brain_mode and (state == State.TRACKING or finish):
                    if new and f.valid and 'x' in f.arm and 'y' in f.arm:
                        t_cap = r.t_capture_local_ns / 1e9
                        raw = np.array([f.arm['x'], f.arm['y'], 0.0])
                        v = self.brain_lock(self.pos_filter(self.median(raw), t_cap), t_cap)
                        self._pointer = v[:2]
                    if new:
                        self._closed = bool(f.arm['closed']) if f.valid and 'closed' in f.arm else None
                    o = self.brain.step(dt, self._pointer, self._closed if state == State.TRACKING else None,
                                        self.cubes)
                    sol = solve(o.p, seed=follower.cmd)
                    ik_ok = bool(sol.ok)
                    if sol.ok:
                        q_target = np.asarray(sol.q, float)
                    g_target, clipped_now = o.gripper, False
                    last = {'hand': f.arm, 'pointer': self._pointer, 'do': o.do.value, 'target': o.target,
                            'held': self.brain.held, 'help': self.brain.assist, 'note': self.brain.note}
                elif state == State.TRACKING and self.arm_mode:
                    if new and f.valid:
                        o = self.copy.step(f.arm, r.t_capture_local_ns / 1e9)
                        q_target, g_target = o.q, o.gripper
                        ik_ok, clipped_now = True, o.clipped
                        last = {'arm': f.arm, 'human': o.human, 'frozen': o.frozen, 'closed': o.closed,
                                'clipped': o.clipped}
                    follower.vmax[:] = np.asarray(s.vmax) * (c.arm.carry_scale if self.copy.grip.snapped else 1.0)
                    if self.copy.frozen:
                        follower.stop()
                        q_target = follower.cmd.copy()
                        self.copy.q = follower.cmd.copy()
                elif state == State.TRACKING and self.hand_mode:
                    if new and f.valid:
                        t_cap = r.t_capture_local_ns / 1e9
                        if not self._depth_set:       # the first hand size = middle depth
                            self.hand_map.set_neutral([f.reach[0], 0.0, 0.0])
                            self._depth_set = True
                        xyz_raw = self.hand_ws.clip_box(self.hand_map(f.reach, 0.0).xyz)
                        xyz_f = self.pos_filter(self.median(xyz_raw), t_cap)
                        self._hand_target = self.lock(xyz_f, t_cap)
                        self._grab = self.gripper_map(f.pinch).snapped if f.hand_ok else None
                        last = {'target_raw': xyz_raw, 'target_filt': xyz_f,
                                'locked': self.lock.locked, 'grab': self._grab}
                    point, g_target, phase = self.snap.step(dt, self._hand_target, self._grab,
                                                            self.cubes)
                    used, sol, clipped = self.hand_ws.reachable_target(point, K.PITCH_DOWN,
                                                                       seed=follower.cmd)
                    ik_ok = bool(sol.ok)
                    if sol.ok:
                        q_target = np.asarray(sol.q, float)
                    clipped_now = bool(clipped)
                    last.update({'target_used': used, 'clipped': bool(clipped),
                                 'assist': 'HAND ' + phase.value})
                elif state == State.TRACKING and self.direct and not self.assist_on:
                    if new and f.valid:
                        t_cap = r.t_capture_local_ns / 1e9
                        xyz_raw = self.mapper(f.reach, 0.0).xyz
                        xyz_f = self.deadband(self.pos_filter(self.median(xyz_raw), t_cap))
                        used, sol, clipped = self.workspace.reachable_target(xyz_f, K.PITCH_DOWN,
                                                                             seed=follower.cmd)
                        ik_ok = bool(sol.ok)
                        if sol.ok:
                            q_target = np.asarray(sol.q, float)
                        clipped_now = bool(clipped)
                        if f.hand_ok:                 # hand not seen: the gripper stays as it is
                            g_target = self.gripper_map(f.pinch).position
                        last = {'target_raw': xyz_raw, 'target_filt': xyz_f, 'target_used': used,
                                'clipped': bool(clipped), 'hand_ok': f.hand_ok, 'assist': 'DIRECT',
                                'ik_pitch': sol.pitch if sol.ok else None}
                elif state == State.TRACKING and (self.planar or self.direct):
                    if new and f.valid:
                        t_cap = r.t_capture_local_ns / 1e9
                        xy_raw = (self.mapper(f.reach, 0.0).xyz[:2] if self.direct
                                  else self.planar_map(f.reach))
                        v = self.deadband(self.pos_filter(self.median(np.array([*xy_raw, 0.0])), t_cap))
                        self._xy = v[:2]
                        self._grab = self.gripper_map(f.pinch).snapped if f.hand_ok else None
                        last = {'target_raw': [*xy_raw, None], 'target_filt': [*self._xy, None],
                                'hand_ok': f.hand_ok, 'grab': self._grab}
                    a = self.assist.step(dt, self._xy, self._grab)
                    used, sol, clipped = self.workspace.reachable_target(a.xyz, K.PITCH_DOWN,
                                                                         seed=follower.cmd)
                    ik_ok = bool(sol.ok)
                    # no branch-flip refusal here (live run 2: 1886 refusals froze the arm ~40 s on
                    # big hand moves). Pointing down and seeded from the command, the IK keeps the
                    # elbow-up branch; the follower still limits speed and acceleration.
                    if sol.ok:
                        q_target = np.asarray(sol.q, float)
                    clipped_now = bool(clipped)
                    g_target = a.gripper
                    last.update({'target_used': used, 'clipped': bool(clipped), 'assist': a.phase.value,
                                 'ik_pitch': sol.pitch if sol.ok else None})
                elif state == State.TRACKING and new and f.valid and f.hand_ok:
                    t_cap = r.t_capture_local_ns / 1e9
                    m = self.mapper(f.reach, f.pitch)
                    xyz_f = self.deadband(self.pos_filter(self.median(m.xyz), t_cap))
                    pitch_f = self.pitch_filter(m.pitch, t_cap)
                    used, sol, clipped = self.workspace.reachable_target(xyz_f, pitch_f, seed=follower.cmd)
                    ik_ok = bool(sol.ok)
                    if sol.ok:
                        jump = float(np.max(np.abs(sol.q - q_target)))
                        if jump > s.max_ik_jump and not engaged_now:
                            refused += 1
                            ik_ok = False
                        else:
                            q_target = np.asarray(sol.q, float)
                    clipped_now = bool(clipped)
                    g = self.gripper_map(f.pinch)
                    g_target = g.position
                    last = {'target_raw': m.xyz, 'pitch_raw': m.pitch, 'target_filt': xyz_f,
                            'pitch_filt': pitch_f, 'target_used': used, 'clipped': bool(clipped),
                            'ik_pitch': sol.pitch if sol.ok else None, 'closure': g.closure,
                            'snapped': g.snapped}
                elif state != State.TRACKING and not homing:
                    follower.stop()                 # HOLD / ENGAGING / IDLE: freeze exactly
                    q_target = follower.cmd.copy()  # where the command is (no drift, no jump)
                    g_follow.stop()                 # gripper too: no finishing an old move
                    g_target = float(g_follow.cmd[0])
                if homing and np.max(np.abs(follower.cmd - np.array(K.HOME))) < 1e-6 \
                        and not np.any(follower.vel):
                    homing = False
                    log.info('home reached; show your hand to re-engage')

                # trial bookkeeping: success = red cube in the bowl for 1 s (after a reset)
                bowl = self.in_bowl()
                if trial_t0 is not None and trial_done_s is None and time.monotonic() - trial_t0 > 2.0:
                    if bowl:
                        in_bowl_since = in_bowl_since or time.monotonic()
                        if time.monotonic() - in_bowl_since >= 1.0:
                            trial_done_s = in_bowl_since - trial_t0
                            log.info(f'trial {trial}: red cube in the bowl after {trial_done_s:.1f} s')
                    else:
                        in_bowl_since = None
                label, tr = '', self.trials
                if tr:
                    put_back, rec_t = tr.step(
                        steady_ns() / 1e9, home=self.cubes_home(), free=self.brain.do.value == 'FREE',
                        following=state == State.TRACKING, in_bowl=bowl and self.brain.held is None)
                    if put_back:
                        threading.Thread(target=self.reset_cubes, daemon=True).start()
                    if rec_t:
                        self._trial_end(rec_t, logger)
                    label, trial = tr.label, tr.index + 1 if tr.step_ != Step.WAIT else 0
                trial_s = (tr.seconds if tr else trial_done_s if trial_done_s is not None
                           else time.monotonic() - trial_t0 if trial_t0 is not None else 0.0)

                q_cmd = follower.step(q_target, dt)
                g_cmd = float(g_follow.step([g_target], dt)[0])
                self.cmd.send_joints(q_cmd)
                self.cmd.set_gripper(g_cmd)

                q_meas = self.cmd.joints()
                if time.monotonic() - t_status >= 0.1:
                    t_status = time.monotonic()
                    ee = K.fk(q_meas)[0] if q_meas is not None else K.fk(q_cmd)[0]
                    gc = self.cfg.gripper
                    gm = self.cmd.gripper_position()
                    gm = g_cmd if gm is None else gm
                    grip = (gm - gc.pos_closed) / (gc.pos_open - gc.pos_closed)
                    bridge.send_to_tracker(Status(
                        self.arm_id, state.value, [round(float(v), 4) for v in ee],
                        round(min(max(grip, 0.0), 1.0), 3), clipped_now and state == State.TRACKING,
                        dict(self.cubes), trial, round(trial_s, 1), trial_done_s is not None,
                        ('' if self.brain.assist else 'HELP OFF ') + self.brain.do.value if self.brain_mode
                        else 'HAND ' + self.snap.phase.value if self.hand_mode
                        else self.assist.phase.value if self.assist_on
                        else 'DIRECT' if self.direct
                        else ('ARM FROZEN' if self.copy.frozen else 'ARM') if self.arm_mode else '',
                        self._hint(state, homing), self.brain.target if self.brain_mode else '',
                        [round(float(v), 4) for v in (q_meas if q_meas is not None else q_cmd)],
                        trial_label=label).encode())
                if logger is not None:
                    rec = {
                        't': (steady_ns() - t0) / 1e9, 't_wall_ns': now_ns,
                        'state': state.value, 'homing': homing, 'new': bool(new),
                        'frame_id': f.frame_id if f else None, 'valid': bool(f.valid) if f else False,
                        'latency_ms': (r.t_arrival_ns - r.t_capture_local_ns) / 1e6 if r else None,
                        'age_ms': (now_ns - r.t_capture_local_ns) / 1e6 if r else None,
                        'reach': f.reach if f else None, 'hand_pitch': f.pitch if f else None,
                        'pinch': f.pinch if f else None, 'keys': f.keys if f else [],
                        'ik_ok': ik_ok, 'ik_refused': refused, 'q_target': q_target, 'q_cmd': q_cmd,
                        'q_meas': q_meas, 'ee_cmd': K.fk(q_cmd)[0],
                        'ee_meas': K.fk(q_meas)[0] if q_meas is not None else None,
                        'g_target': g_target, 'g_cmd': g_cmd, 'g_meas': self.cmd.gripper_position(),
                        'offset_ms': bridge.offset_ns / 1e6, 'rtt_ms': bridge.rtt_ns / 1e6,
                    }
                    if (state == State.TRACKING and (new or self.assist_on or self.hand_mode)) or self.brain_mode:
                        rec.update(last)
                    if self.cubes:
                        rec['cubes'] = dict(self.cubes)
                        rec['in_bowl'] = bowl
                    rec['trial'] = trial
                    rec['t_sim'] = self.get_clock().now().nanoseconds / 1e9
                    if tr:
                        rec['try_step'], rec['try_counted'] = tr.step_.value, tr.counted
                    rec['trial_s'] = round(trial_s, 2)
                    rec['trial_done'] = trial_done_s is not None
                    logger.log(**rec)

                if time.monotonic() - t_info >= 2.0:
                    lat = (r.t_arrival_ns - r.t_capture_local_ns) / 1e6 if r else float('nan')
                    log.info(f'{state.value:<9} frames {frames_win / (time.monotonic() - t_info):4.1f}/s '
                             f'latency {lat:5.1f} ms  ee {np.round(K.fk(q_cmd)[0], 3)}  '
                             f'gripper {g_cmd:+.4f}  sync {"ok" if bridge.synced else "waiting"}')
                    frames_win, t_info = 0, time.monotonic()

                next_tick += dt
                delay = next_tick - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_tick = time.monotonic()  # fell behind: don't burst
        finally:
            bridge.close()
            if logger is not None:
                logger.close()
                log.info(f'session log closed: {logger.path}')
        return 0


def main(argv=None) -> int:
    rclpy.init(args=argv)
    node = TeleopNode()
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    def spin():
        try:
            ex.spin()
        except Exception:          # ExternalShutdownException on Ctrl-C: nothing to report
            pass

    th = threading.Thread(target=spin, daemon=True)
    th.start()
    stop = threading.Event()
    code = 0
    try:
        code = node.run(stop)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        ex.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return code


if __name__ == '__main__':
    sys.exit(main())
