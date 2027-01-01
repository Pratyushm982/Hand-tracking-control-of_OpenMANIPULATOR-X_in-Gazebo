"""Arm commander: the one place our code talks to the official ROBOTIS controllers.

- Arm: streams single-point ``JointTrajectory`` messages to the joint trajectory controller
  (``/arm_controller/joint_trajectory``). Each point is reached ``horizon`` seconds after it is
  sent; with a horizon of two control periods the next message always replaces the current one
  before it ends, so the arm never stops between messages (no stop-and-go).
- Gripper: ``control_msgs/action/GripperCommand`` goals to ``/gripper_controller/gripper_cmd``,
  rate-limited (at most one goal per ``gripper_min_period`` s, only when the target moved more
  than ``gripper_deadband`` m). The latest wanted position is always sent eventually.

Nothing is hard-coded to one arm: the namespace, joint names and topics are parameters whose
defaults are the ROBOTIS names.

    ros2 run openx_hand_teleop arm_commander                 # node: forwards ~/joint_command
    ros2 run openx_hand_teleop arm_commander --test-sine 20  # Phase 4 streaming test
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import GripperCommand
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from teleop_core import kinematics as K

DEFAULT_JOINTS = list(K.JOINT_NAMES)
DEFAULT_GRIPPER_JOINT = K.GRIPPER_JOINT


def _duration(seconds: float) -> Duration:
    ns = int(round(seconds * 1e9))
    return Duration(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


class ArmCommander:
    """Owns the publishers/clients for one arm on a given node."""

    def __init__(self, node: Node):
        self.node = node
        p = node.declare_parameter
        self.arm_id = p('arm_id', 'a1').value
        self.joint_names = list(p('joint_names', DEFAULT_JOINTS).value)
        self.gripper_joint = p('gripper_joint', DEFAULT_GRIPPER_JOINT).value
        self.rate_hz = float(p('rate_hz', 50.0).value)
        self.horizon = float(p('horizon_periods', 2.0).value) / self.rate_hz
        self.gripper_min_period = float(p('gripper_min_period', 0.1).value)
        self.gripper_deadband = float(p('gripper_deadband', 0.0005).value)
        self.gripper_max_effort = float(p('gripper_max_effort', 0.0).value)
        traj_topic = p('trajectory_topic', 'arm_controller/joint_trajectory').value
        gripper_action = p('gripper_action', 'gripper_controller/gripper_cmd').value
        states_topic = p('joint_states_topic', 'joint_states').value

        self._lock = threading.Lock()
        self._state: dict[str, tuple[float, float]] = {}
        self._state_stamp = None
        self.state_log: list[tuple[float, np.ndarray, np.ndarray]] | None = None

        self.pub = node.create_publisher(JointTrajectory, traj_topic, 10)
        self.gripper = ActionClient(node, GripperCommand, gripper_action)
        node.create_subscription(JointState, states_topic, self._on_state, 20)

        self._g_want: float | None = None
        self._g_sent: float | None = None
        self._g_sent_t = -1e9
        self._g_last_result = None
        node.create_timer(0.02, self._gripper_tick)

    # ---------------------------------------------------------------- state
    def _on_state(self, msg: JointState) -> None:
        with self._lock:
            for i, n in enumerate(msg.name):
                pos = msg.position[i] if i < len(msg.position) else math.nan
                vel = msg.velocity[i] if i < len(msg.velocity) else math.nan
                self._state[n] = (pos, vel)
            self._state_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if self.state_log is not None:
                q = np.array([self._state.get(n, (math.nan, math.nan))[0] for n in self.joint_names])
                v = np.array([self._state.get(n, (math.nan, math.nan))[1] for n in self.joint_names])
                self.state_log.append((self._state_stamp, q, v))

    def joints(self) -> np.ndarray | None:
        """Latest measured arm joint positions (None until all are known)."""
        with self._lock:
            if not all(n in self._state for n in self.joint_names):
                return None
            return np.array([self._state[n][0] for n in self.joint_names])

    def gripper_position(self) -> float | None:
        with self._lock:
            s = self._state.get(self.gripper_joint)
            return None if s is None else s[0]

    def wait_ready(self, timeout: float = 30.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.joints() is not None and self.gripper.server_is_ready() \
                    and self.pub.get_subscription_count() > 0:
                return True
            time.sleep(0.1)
        return False

    # ---------------------------------------------------------------- arm
    def send_joints(self, q, horizon: float | None = None) -> None:
        """Stream one setpoint: the controller reaches ``q`` ``horizon`` s from now."""
        q = np.asarray(q, dtype=float)
        if q.shape != (len(self.joint_names),) or not np.all(np.isfinite(q)):
            self.node.get_logger().warn(f'refused joint command {q!r}')
            return
        msg = JointTrajectory()
        msg.joint_names = self.joint_names  # header.stamp left at 0 = start now
        pt = JointTrajectoryPoint()
        pt.positions = [float(x) for x in q]
        pt.time_from_start = _duration(self.horizon if horizon is None else horizon)
        msg.points = [pt]
        self.pub.publish(msg)

    # ---------------------------------------------------------------- gripper
    def set_gripper(self, position: float) -> None:
        """Ask for a finger position (m); sent by the rate-limited gripper timer."""
        lo, hi = K.GRIPPER_LIMITS
        self._g_want = float(min(hi, max(lo, position)))

    def _gripper_tick(self) -> None:
        want = self._g_want
        if want is None or not self.gripper.server_is_ready():
            return
        now = time.monotonic()
        if self._g_sent is not None and abs(want - self._g_sent) < self.gripper_deadband:
            return
        if now - self._g_sent_t < self.gripper_min_period:
            return
        goal = GripperCommand.Goal()
        goal.command.position = want
        goal.command.max_effort = self.gripper_max_effort
        self.gripper.send_goal_async(goal)
        self._g_sent, self._g_sent_t = want, now


# -------------------------------------------------------------------- streaming test
def sine_test(cmd: ArmCommander, seconds: float, freq: float = 0.5,
              amp=(0.4, 0.25, 0.0, 0.0), ramp_s: float = 2.0, log_dir: str | None = None) -> bool:
    """0.5 Hz sinusoid on joint1/joint2 around home; RMS error and stop-and-go per joint.

    The reference is defined in sim time. Each tick sends the reference ``horizon`` s ahead, so the
    controller is meant to be *at* ref(t) at time t; the error is measured(t) - ref(t) at every
    /joint_states sample (100 Hz). Metrics skip the first ``ramp_s`` s (amplitude ramp-in).
    """
    node, log = cmd.node, cmd.node.get_logger()
    home = np.array(K.HOME)
    amp = np.array(amp)
    dt = 1.0 / cmd.rate_hz
    w = 2 * math.pi * freq

    def now() -> float:
        return node.get_clock().now().nanoseconds * 1e-9

    def ref(t: float) -> np.ndarray:
        env = min(1.0, max(0.0, t / ramp_s))
        env = env * env * (3 - 2 * env)  # smoothstep ramp-in
        return home + env * amp * np.sin(w * t)

    # Go to home first (slowly), then start.
    q0 = cmd.joints()
    log.info(f'moving to home from {np.round(q0, 3)}')
    cmd.send_joints(home, horizon=2.0)
    time.sleep(2.5)

    cmd.state_log = []
    t0 = now()
    sent = []
    next_tick = time.monotonic()
    while True:
        t = now() - t0
        if t > seconds + ramp_s:
            break
        target = ref(t + cmd.horizon)
        cmd.send_joints(target)
        sent.append((time.monotonic(), target))
        next_tick += dt
        time.sleep(max(0.0, next_tick - time.monotonic()))
    time.sleep(0.3)
    samples, cmd.state_log = cmd.state_log, None

    rows = [(ts - t0, q, v) for ts, q, v in samples if ramp_s <= ts - t0 <= seconds + ramp_s]
    if len(rows) < 50:
        log.error(f'only {len(rows)} joint_state samples in the window')
        return False
    T = np.array([r[0] for r in rows])
    Q = np.array([r[1] for r in rows])
    V = np.array([r[2] for r in rows])
    R = np.array([ref(t) for t in T])
    err = Q - R
    rms = np.sqrt(np.mean(err ** 2, axis=0))
    cycles = (T[-1] - T[0]) * freq
    gaps = np.diff([s_[0] for s_ in sent])
    ok = True
    print(f'streaming test: {seconds:.0f} s at {freq} Hz, {len(rows)} samples, '
          f'{len(sent)} commands ({len(sent) / (seconds + ramp_s):.1f} Hz), {cycles:.1f} cycles')
    print(f'  send interval: median {np.median(gaps) * 1000:.1f} ms, max {np.max(gaps) * 1000:.1f} ms, '
          f'{int(np.sum(gaps > cmd.horizon))} gaps longer than the {cmd.horizon * 1000:.0f} ms horizon')
    for j, name in enumerate(cmd.joint_names):
        if amp[j] == 0:
            continue
        vpk = amp[j] * w
        # velocity sign reversals in each whole cycle, ignoring |v| < 5 % of the peak (noise);
        # a smooth sine has exactly 2 per cycle, stop-and-go adds more
        sv = np.sign(np.where(np.abs(V[:, j]) < 0.05 * vpk, 0.0, V[:, j]))
        counts = []
        for k in range(int(cycles)):
            m = (T >= T[0] + k / freq) & (T < T[0] + (k + 1) / freq)
            c = sv[m][sv[m] != 0]
            counts.append(int(np.sum(c[1:] != c[:-1])))
        per_cycle = max(counts) if counts else 99
        # stalls: the arm (nearly) stopped while the reference was moving fast
        vref = amp[j] * w * np.cos(w * T)
        stalls = int(np.sum((np.abs(V[:, j]) < 0.1 * vpk) & (np.abs(vref) > 0.5 * vpk)))
        lag = float(np.mean(np.abs(err[:, j])) / (vpk * 2 / math.pi)) if vpk else 0.0
        good = rms[j] < 0.02 and per_cycle <= 2
        ok &= good
        print(f'  {name}: RMS error {rms[j]:.4f} rad, max {np.max(np.abs(err[:, j])):.4f} rad, '
              f'max {per_cycle} velocity reversals/cycle, {stalls} stalled samples, '
              f'~{lag * 1000:.0f} ms equivalent lag -> {"PASS" if good else "FAIL"}')
    if log_dir:
        try:
            from teleop_core.session_log import SessionLogger
            path = SessionLogger.new_path(log_dir, arm_id=cmd.arm_id, tag='sine')
            with SessionLogger(path, meta={'test': 'sine', 'freq': freq, 'amp': amp.tolist(),
                                           'horizon': cmd.horizon, 'rate_hz': cmd.rate_hz},
                               arm_id=cmd.arm_id) as lg:
                for (t, q, v), r in zip(rows, R):
                    lg.log(t=t, q=q, v=v, ref=r)
            print(f'  log: {path}')
        except Exception as e:  # logging must never fail the test
            log.warn(f'could not write log: {e}')
    cmd.send_joints(home, horizon=1.5)
    print('streaming test:', 'PASS' if ok else 'FAIL')
    return ok


# -------------------------------------------------------------------- node
class ArmCommanderNode(Node):
    """Forwards the latest ``~/joint_command`` (JointState: arm joints + optional gripper) at rate_hz."""

    def __init__(self):
        super().__init__('arm_commander', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.cmd = ArmCommander(self)
        self._latest: np.ndarray | None = None
        self.create_subscription(JointState, '~/joint_command', self._on_cmd, 10)
        self.create_timer(1.0 / self.cmd.rate_hz, self._tick)

    def _on_cmd(self, msg: JointState) -> None:
        named = dict(zip(msg.name, msg.position))
        if all(n in named for n in self.cmd.joint_names):
            self._latest = np.array([named[n] for n in self.cmd.joint_names])
        if self.cmd.gripper_joint in named:
            self.cmd.set_gripper(named[self.cmd.gripper_joint])

    def _tick(self) -> None:
        if self._latest is not None:
            self.cmd.send_joints(self._latest)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog='arm_commander')
    ap.add_argument('--test-sine', type=float, metavar='SECONDS',
                    help='run the 0.5 Hz joint1/joint2 streaming test for SECONDS and exit')
    ap.add_argument('--log-dir', default=str(Path.cwd() / 'data' / 'phase4'),
                    help='where the streaming test writes its JSONL log')
    args, ros_args = ap.parse_known_args(argv)

    rclpy.init(args=['arm_commander'] + ros_args)
    node = ArmCommanderNode()
    ex = SingleThreadedExecutor()  # lighter than the multi-threaded one: less GIL contention with the send loop
    ex.add_node(node)
    code = 0
    try:
        if args.test_sine:
            th = threading.Thread(target=ex.spin, daemon=True)
            th.start()
            if not node.cmd.wait_ready(30.0):
                print('arm_commander: controllers / joint_states not ready after 30 s')
                code = 2
            else:
                node._latest = None  # the test drives the arm itself
                code = 0 if sine_test(node.cmd, args.test_sine, log_dir=args.log_dir) else 1
        else:
            ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        ex.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return code


if __name__ == '__main__':
    sys.exit(main())
