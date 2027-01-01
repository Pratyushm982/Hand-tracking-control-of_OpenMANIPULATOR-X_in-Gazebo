"""Scripted pick-and-place of the red cube into the bowl, without any hand input (Phase 4).

Proves that the world, our IK, the follower and the arm commander can grasp reliably before the
hand tracker is involved. Each run:
    reset cubes -> home -> above cube -> open -> straight down -> close -> lift -> above bowl
    -> open (drop) -> home -> success if the red cube rests inside the bowl.

    ros2 run openx_hand_teleop scripted_pick --runs 5

Cube poses come from /model/<cube>/pose (PosePublisher in the world, bridged by sim.launch.py). Cubes are
reset between runs with Gazebo's /world/<world>/set_pose service (`gz service`).
The cube start poses and bowl region defaults match worlds/pick_place.sdf.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from tf2_msgs.msg import TFMessage

from teleop_core import kinematics as K
from teleop_core.safety import Follower

from .arm_commander import ArmCommander

CUBES = {  # name: (x, y, z) start pose; yaw faces the arm base (as in pick_place.sdf)
    'red_cube': (0.17, 0.06, 0.0145),
    'green_cube': (0.19, -0.04, 0.0145),
    'blue_cube': (0.10, 0.15, 0.0145),
}
BOWL_XY = (0.06, -0.17)
BOWL_INNER_HALF = (0.061, 0.046)   # along / across the robot's reach


class ScriptedPick(Node):
    def __init__(self, args):
        super().__init__('scripted_pick', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.args = args
        self.cmd = ArmCommander(self)
        self.dt = 1.0 / self.cmd.rate_hz
        self._poses: dict[str, tuple[np.ndarray, float]] = {}
        self._plock = threading.Lock()
        for name in CUBES:
            self.create_subscription(TFMessage, f'/model/{name}/pose',
                                     lambda m, n=name: self._on_poses(n, m), 10)
        self.follower: Follower | None = None

    # ---------------------------------------------------------------- world
    def _on_poses(self, name: str, msg: TFMessage) -> None:
        if not msg.transforms:
            return
        tf = msg.transforms[0]  # the model's own pose (only publish_model_pose is on)
        t, r = tf.transform.translation, tf.transform.rotation
        yaw = math.atan2(2 * (r.w * r.z + r.x * r.y), 1 - 2 * (r.y * r.y + r.z * r.z))
        with self._plock:
            self._poses[name] = (np.array([t.x, t.y, t.z]), yaw)

    def cube(self, name: str):
        with self._plock:
            return self._poses.get(name)

    def reset_cubes(self) -> bool:
        ok = True
        for name, (x, y, z) in CUBES.items():
            yaw = math.atan2(y, x)
            req = (f'name: "{name}", position: {{x: {x}, y: {y}, z: {z + 0.002}}}, '
                   f'orientation: {{x: 0, y: 0, z: {math.sin(yaw / 2):.6f}, w: {math.cos(yaw / 2):.6f}}}')
            r = subprocess.run(['gz', 'service', '-s', f'/world/{self.args.world}/set_pose',
                                '--reqtype', 'gz.msgs.Pose', '--reptype', 'gz.msgs.Boolean',
                                '--timeout', '3000', '--req', req],
                               capture_output=True, text=True, timeout=10)
            ok &= 'true' in r.stdout
        time.sleep(0.8)  # let them settle
        return ok

    # ---------------------------------------------------------------- motion
    def _tick(self, target_q) -> np.ndarray:
        q = self.follower.step(target_q, self.dt)
        self.cmd.send_joints(q)
        time.sleep(self.dt)
        return q

    def move_joints(self, q_target, timeout: float = 8.0) -> None:
        q_target = np.asarray(q_target, dtype=float)
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            q = self._tick(q_target)
            if np.max(np.abs(q - q_target)) < 1e-6 and not np.any(self.follower.vel):
                break
        self.settle()

    def ik(self, p, pitch=K.PITCH_DOWN):
        s = K.ik_auto_pitch(p, preferred=pitch, seed=self.follower.cmd)
        if not s.ok:
            raise RuntimeError(f'IK failed for {np.round(p, 3)}: {s.message}')
        return s.q

    def move_line(self, p0, p1, speed: float = 0.06) -> None:
        """Straight tool line from p0 to p1 (IK every tick, then the follower limits it)."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        n = max(1, int(math.ceil(np.linalg.norm(p1 - p0) / (speed * self.dt))))
        for i in range(1, n + 1):
            self._tick(self.ik(p0 + (p1 - p0) * i / n))
        self.move_joints(self.ik(p1))

    def settle(self, tol: float = 0.01, timeout: float = 2.0) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            q = self.cmd.joints()
            if q is not None and np.max(np.abs(q - self.follower.cmd)) < tol:
                return
            self.cmd.send_joints(self.follower.cmd)
            time.sleep(self.dt)

    def gripper(self, pos: float, wait: float) -> None:
        self.cmd.set_gripper(pos)
        end = time.monotonic() + wait
        while time.monotonic() < end:  # keep streaming the arm hold while the fingers move
            self.cmd.send_joints(self.follower.cmd)
            time.sleep(self.dt)

    # ---------------------------------------------------------------- one run
    def run_once(self, i: int) -> bool:
        a = self.args
        home = np.array(K.HOME)
        self.gripper(a.open, 0.3)
        self.move_joints(home)
        if not self.reset_cubes():
            print(f'run {i}: cube reset failed')
            return False
        c = self.cube('red_cube')
        if c is None:
            print(f'run {i}: no red_cube pose')
            return False
        cp = c[0]
        above = np.array([cp[0], cp[1], a.approach_z])
        grasp = np.array([cp[0], cp[1], a.grasp_z])
        bowl_above = np.array([BOWL_XY[0], BOWL_XY[1], a.drop_z])

        self.move_joints(self.ik(above))
        self.gripper(a.open, 0.4)
        self.move_line(above, grasp, speed=0.04)
        q_meas = self.cmd.joints()
        tool, pitch = K.fk(q_meas)
        g_open = self.cmd.gripper_position()
        self.gripper(a.close, a.close_wait)
        g_closed = self.cmd.gripper_position()
        self.move_line(grasp, above, speed=0.04)
        held = (self.cube('red_cube') or (np.zeros(3), 0))[0][2] > 0.045
        if a.verbose:
            print(f'  run {i}: cube {np.round(cp, 4)}, tool at grasp {np.round(tool, 4)} pitch {pitch:.3f}; '
                  f'finger {g_open:.4f} -> {g_closed:.4f} (target {a.close})')
        self.move_joints(self.ik(bowl_above))
        self.gripper(a.open, 0.8)
        self.move_joints(home)
        time.sleep(1.0)

        end = self.cube('red_cube')
        if end is None:
            print(f'run {i}: lost the red_cube pose')
            return False
        p = end[0]
        byaw = math.atan2(BOWL_XY[1], BOWL_XY[0])
        d = p[:2] - np.array(BOWL_XY)
        dx = math.cos(byaw) * d[0] + math.sin(byaw) * d[1]
        dy = -math.sin(byaw) * d[0] + math.cos(byaw) * d[1]
        inside = abs(dx) < BOWL_INNER_HALF[0] and abs(dy) < BOWL_INNER_HALF[1] and p[2] < 0.04
        print(f'run {i}: lifted={held} cube_end=({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) '
              f'-> {"success" if inside else "FAIL"}')
        return inside

    def run(self) -> int:
        if not self.cmd.wait_ready(30.0):
            print('scripted_pick: controllers / joint_states not ready after 30 s')
            return -1
        end = time.monotonic() + 10
        while self.cube('red_cube') is None and time.monotonic() < end:
            time.sleep(0.1)
        if self.cube('red_cube') is None:
            print('scripted_pick: no pose on /model/red_cube/pose (is the pick_place world running?)')
            return -1
        self.follower = Follower([1.0] * 4, [2.5] * 4, self.cmd.joints())
        wins = 0
        for i in range(1, self.args.runs + 1):
            try:
                wins += int(self.run_once(i))
            except RuntimeError as e:
                print(f'run {i}: {e}')
        print(f'{wins}/{self.args.runs} success')
        return wins


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog='scripted_pick')
    ap.add_argument('--runs', type=int, default=5)
    ap.add_argument('--world', default='pick_place')
    ap.add_argument('--approach-z', type=float, default=0.09, help='tool height above the cube (m)')
    ap.add_argument('--grasp-z', type=float, default=0.028, help='tool height when closing (m)')
    ap.add_argument('--drop-z', type=float, default=0.09, help='tool height over the bowl (m)')
    ap.add_argument('--open', type=float, default=0.019, help='gripper_left_joint open (m)')
    ap.add_argument('--close', type=float, default=-0.009,
                    help='gripper_left_joint closing target (m); a 30 mm cube is touched near -0.006')
    ap.add_argument('--close-wait', type=float, default=1.0)
    ap.add_argument('--verbose', action='store_true', help='print tool and finger positions at the grasp')
    args, ros_args = ap.parse_known_args(argv)

    rclpy.init(args=['scripted_pick'] + ros_args)
    node = ScriptedPick(args)
    ex = SingleThreadedExecutor()  # lighter than the multi-threaded one: less GIL contention with the send loop
    ex.add_node(node)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()
    try:
        wins = node.run()
    except KeyboardInterrupt:
        wins = -1
    finally:
        ex.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if wins == args.runs else 1


if __name__ == '__main__':
    sys.exit(main())
