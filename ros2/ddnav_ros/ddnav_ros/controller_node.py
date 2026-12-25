"""Local controller: pure pursuit, DWA or the trained RL policy, on the EKF pose and the lidar."""
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool

from ddnav.control import DWA, Observation, PurePursuit
from ddnav.robot import DiffDrive

from .common import LATCHED, pose_of


def make(name, policy):
    if name == "pure_pursuit":
        return PurePursuit()
    if name == "dwa":
        return DWA()
    if name == "rl":
        from ddnav.rl import RLController, load_policy
        return RLController(load_policy(policy))
    raise ValueError(f"unknown controller {name}")


class ControllerNode(Node):
    def __init__(self):
        super().__init__("controller")
        self.declare_parameter("controller", "dwa")
        self.declare_parameter("policy", "")
        self.declare_parameter("goal_tolerance", 0.2)
        self.robot = DiffDrive()
        self.ctrl = make(self.get_parameter("controller").value, self.get_parameter("policy").value)
        self.tol = self.get_parameter("goal_tolerance").value
        self.pose = self.scan = self.twist = None
        self.active = False
        self.warned = False
        self.plan_time = None
        self.cmd = self.create_publisher(Twist, "cmd_vel", 10)
        self.reached = self.create_publisher(Bool, "goal_reached", 10)
        self.create_subscription(Path, "plan", self.on_plan, LATCHED)
        self.create_subscription(Odometry, "ekf/odom", lambda m: setattr(self, "pose", pose_of(m)), 10)
        self.create_subscription(Odometry, "odom", self.on_odom, 10)
        self.create_subscription(LaserScan, "scan", self.on_scan, 10)
        self.create_timer(self.robot.dt, self.tick)

    def on_plan(self, msg):
        pts = np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses])
        if len(pts) < 2:
            return
        self.ctrl.reset(pts, self.robot)
        self.active = True
        self.plan_time = self.get_clock().now()
        self.get_logger().info(f"following a path of {len(pts)} points with {self.ctrl.name}")

    def on_odom(self, msg):
        self.twist = (msg.twist.twist.linear.x, msg.twist.twist.angular.z)

    def on_scan(self, msg):
        r = np.asarray(msg.ranges, dtype=float)
        r = np.where(np.isfinite(r), r, msg.range_max)
        ang = msg.angle_min + msg.angle_increment * np.arange(len(r))
        self.scan = (np.clip(r, 0.0, msg.range_max), ang, msg.range_max)

    def tick(self):
        if not self.active or self.pose is None:
            return
        if self.scan is None:
            # Without a GPU, headless Gazebo may not render the lidar. Pure pursuit can still follow
            # the path on the EKF pose, so after a grace period drive on an empty scan and say so.
            waited = (self.get_clock().now() - self.plan_time).nanoseconds * 1e-9
            if waited < 3.0:
                return
            if not self.warned:
                self.get_logger().warn("no /scan received: driving without obstacle sensing")
                self.warned = True
            ang = -np.pi + 2 * np.pi / 72 * np.arange(72)
            self.scan = None
            scan = (np.full(72, 8.0), ang, 8.0)
        else:
            scan = self.scan
        if self.ctrl.done(self.pose, self.tol):
            self.cmd.publish(Twist())
            self.active = False
            self.reached.publish(Bool(data=True))
            self.get_logger().info("goal reached")
            return
        v, w = self.twist or (0.0, 0.0)
        obs = Observation(self.pose, v, w, *scan)
        v_cmd, w_cmd = self.ctrl.act(obs)
        t = Twist()
        t.linear.x, t.angular.z = float(v_cmd), float(w_cmd)
        self.cmd.publish(t)


def main():
    rclpy.init()
    node = ControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cmd.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()
