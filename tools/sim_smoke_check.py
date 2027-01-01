"""Phase 2 smoke check for the running OpenMANIPULATOR-X sim (run in WSL with tools/wsl_env.sh sourced).

Waits for the three ROBOTIS controllers to be active, moves joint1 to 0.5 rad with a one-point
JointTrajectory, sends a GripperCommand goal, and measures the real-time factor from /clock.
Every wait has a timeout, so it never hangs. Exit code 0 = all checks passed.

    python3 tools/sim_smoke_check.py [--ns ""] [--timeout 60]
"""

from __future__ import annotations

import argparse
import sys
import time

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import GripperCommand
from controller_manager_msgs.srv import ListControllers
from rclpy.action import ActionClient
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

EXPECTED = ("joint_state_broadcaster", "arm_controller", "gripper_controller")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", default="", help="arm namespace prefix, e.g. /arm1 (default: none)")
    ap.add_argument("--timeout", type=float, default=60.0)
    a = ap.parse_args()
    ns = a.ns.rstrip("/")

    rclpy.init()
    node = rclpy.create_node("openx_smoke_check")
    joints: dict[str, float] = {}
    clock: list[tuple[float, float]] = []
    node.create_subscription(JointState, f"{ns}/joint_states",
                             lambda m: joints.update(dict(zip(m.name, m.position))), 10)
    node.create_subscription(Clock, "/clock",
                             lambda m: clock.append((time.monotonic(), m.clock.sec + m.clock.nanosec * 1e-9)), 10)
    results: list[tuple[str, bool, str]] = []

    def spin_for(seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)

    # 1. controllers active
    cli = node.create_client(ListControllers, f"{ns}/controller_manager/list_controllers")
    states: dict[str, str] = {}
    t0 = time.monotonic()
    while time.monotonic() - t0 < a.timeout:
        if cli.wait_for_service(timeout_sec=1.0):
            fut = cli.call_async(ListControllers.Request())
            rclpy.spin_until_future_complete(node, fut, timeout_sec=3.0)
            if fut.done() and fut.result() is not None:
                states = {c.name: c.state for c in fut.result().controller}
                if all(states.get(n) == "active" for n in EXPECTED):
                    break
        spin_for(1.0)
    ok = all(states.get(n) == "active" for n in EXPECTED)
    results.append(("controllers active", ok, f"{states} after {time.monotonic() - t0:.1f} s"))
    if not ok:
        return report(node, results)

    # 2. joint1 -> 0.5 rad
    pub = node.create_publisher(JointTrajectory, f"{ns}/arm_controller/joint_trajectory", 10)
    spin_for(1.0)  # let the subscription match
    msg = JointTrajectory()
    msg.joint_names = ["joint1", "joint2", "joint3", "joint4"]
    msg.points = [JointTrajectoryPoint(positions=[0.5, -1.0, 1.0, 0.0], time_from_start=Duration(sec=2))]
    pub.publish(msg)
    spin_for(4.0)
    j1 = joints.get("joint1", float("nan"))
    results.append(("joint1 within 0.02 of 0.5", abs(j1 - 0.5) <= 0.02,
                    "joints " + str({k: round(v, 4) for k, v in sorted(joints.items())})))

    # 3. gripper goal
    ac = ActionClient(node, GripperCommand, f"{ns}/gripper_controller/gripper_cmd")
    g_before = joints.get("gripper_left_joint", float("nan"))
    detail, ok = "action server not available", False
    if ac.wait_for_server(timeout_sec=10.0):
        goal = GripperCommand.Goal()
        goal.command.position = 0.01
        goal.command.max_effort = 1.0
        gf = ac.send_goal_async(goal)
        rclpy.spin_until_future_complete(node, gf, timeout_sec=5.0)
        handle = gf.result() if gf.done() else None
        if handle is not None and handle.accepted:
            rf = handle.get_result_async()
            rclpy.spin_until_future_complete(node, rf, timeout_sec=10.0)
            spin_for(1.0)
            res = rf.result() if rf.done() else None
            g_after = joints.get("gripper_left_joint", float("nan"))
            right = joints.get("gripper_right_joint", float("nan"))
            moved = abs(g_after - g_before) > 0.002
            ok = res is not None and moved
            detail = (f"status {res.status if res else 'timeout'}, "
                      f"reached {res.result.reached_goal if res else '-'}, stalled {res.result.stalled if res else '-'}; "
                      f"gripper_left {g_before:.4f} -> {g_after:.4f}, gripper_right {right:.4f}")
        else:
            detail = "goal rejected or no response"
    results.append(("gripper goal returns and gripper_left_joint moves", ok, detail))

    # 4. real-time factor over the last samples
    spin_for(5.0)
    rtf = "n/a"
    if len(clock) > 10:
        (w0, s0), (w1, s1) = clock[-int(len(clock) * 0.8)], clock[-1]
        if w1 > w0:
            rtf = f"{(s1 - s0) / (w1 - w0):.2f}"
    results.append(("real-time factor (info)", True, rtf))
    return report(node, results)


def report(node, results) -> int:
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    node.destroy_node()
    rclpy.shutdown()
    return 0 if all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
