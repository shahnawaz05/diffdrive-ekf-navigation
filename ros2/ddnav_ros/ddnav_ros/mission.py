"""Sends a list of goals one after another and scores each against the simulator's ground truth.

Without a goals parameter it visits the far end of the first aisle, the near end of the second and
comes back to the start. Results go to the log and to a JSON file; the node exits when done so a
headless launch ends by itself.
"""
import json
import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Bool

from ddnav.world import warehouse

from .common import pose_of


class Mission(Node):
    def __init__(self):
        super().__init__("mission")
        self.declare_parameter("world_seed", 3)
        self.declare_parameter("goals", [0.0])
        self.declare_parameter("timeout", 120.0)
        self.declare_parameter("output", "/tmp/ddnav_mission.json")
        self.declare_parameter("x0", 2.0)
        self.declare_parameter("y0", 1.2)
        g = list(self.get_parameter("goals").value)
        if len(g) >= 2:
            self.goals = np.array(g[: len(g) // 2 * 2]).reshape(-1, 2)
        else:
            w = warehouse(self.get_parameter("world_seed").value)
            rows = sorted([a for a in w.aisles if abs(a[0][1] - a[1][1]) < 1e-9], key=lambda a: a[0][1])
            (ax0, ay), (ax1, _) = rows[1]
            (bx0, by), _ = rows[2]
            self.goals = np.array([(ax1 - 0.8, ay), (bx0 + 0.8, by),
                                   (self.get_parameter("x0").value, self.get_parameter("y0").value)])
        self.timeout = self.get_parameter("timeout").value
        self.truth = self.est = None
        self.err = []
        self.results = []
        self.k = -1
        self.t_start = None
        self.reached = False
        self.goal_pub = self.create_publisher(PoseStamped, "goal_pose", 10)
        self.create_subscription(Odometry, "truth", self.on_truth, 20)
        self.create_subscription(Odometry, "ekf/odom", lambda m: setattr(self, "est", pose_of(m)), 20)
        self.create_subscription(Bool, "goal_reached", lambda m: setattr(self, "reached", True), 10)
        self.create_timer(0.5, self.tick)
        self.done = False

    def on_truth(self, msg):
        self.truth = pose_of(msg)
        if self.est is not None and self.k >= 0:
            self.err.append(float(np.linalg.norm(self.truth[:2] - self.est[:2])))

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def send(self):
        self.k += 1
        self.reached = False
        self.err = []
        x, y = self.goals[self.k]
        m = PoseStamped()
        m.header.frame_id = "map"
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.position.x, m.pose.position.y = float(x), float(y)
        m.pose.orientation.w = 1.0
        self.goal_pub.publish(m)
        self.t_start = self.now()
        self.get_logger().info(f"goal {self.k + 1}/{len(self.goals)}: ({x:.2f}, {y:.2f})")

    def tick(self):
        if self.done or self.truth is None or self.est is None:
            return
        if self.k < 0:
            self.send()
            return
        elapsed = self.now() - self.t_start
        if self.reached or elapsed > self.timeout:
            goal = self.goals[self.k]
            dist = float(np.linalg.norm(self.truth[:2] - goal))
            r = {"goal": goal.tolist(), "reached": bool(self.reached), "true_distance_to_goal": dist,
                 "success": bool(self.reached and dist < 0.3), "time": elapsed,
                 "ekf_error_mean": float(np.mean(self.err)) if self.err else math.nan,
                 "ekf_error_max": float(np.max(self.err)) if self.err else math.nan,
                 "ekf_error_final": float(np.linalg.norm(self.truth[:2] - self.est[:2]))}
            self.results.append(r)
            self.get_logger().info(json.dumps(r))
            if self.k + 1 < len(self.goals):
                self.send()
            else:
                self.finish()

    def finish(self):
        self.done = True
        ok = sum(r["success"] for r in self.results)
        self.get_logger().info(f"MISSION DONE: {ok}/{len(self.results)} goals reached within 0.3 m of the true goal")
        with open(self.get_parameter("output").value, "w") as f:
            json.dump(self.results, f, indent=1)
        raise SystemExit


def main():
    rclpy.init()
    node = Mission()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
