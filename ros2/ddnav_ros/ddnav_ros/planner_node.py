"""Global planner: A* on the known warehouse map from the current EKF pose to each /goal_pose."""
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node

from ddnav.planning import GridPlanner
from ddnav.world import warehouse

from .common import LATCHED, pose_of, quat


class PlannerNode(Node):
    def __init__(self):
        super().__init__("planner")
        self.declare_parameter("world_seed", 3)
        self.declare_parameter("robot_radius", 0.20)
        self.world = warehouse(self.get_parameter("world_seed").value)
        self.planner = GridPlanner(self.world, self.get_parameter("robot_radius").value)
        self.pose = None
        self.path_pub = self.create_publisher(Path, "plan", LATCHED)
        self.map_pub = self.create_publisher(OccupancyGrid, "map", LATCHED)
        self.create_subscription(Odometry, "ekf/odom", lambda m: setattr(self, "pose", pose_of(m)), 10)
        self.create_subscription(PoseStamped, "goal_pose", self.on_goal, 10)
        self.publish_map()

    def publish_map(self):
        occ = self.world.occupancy()
        m = OccupancyGrid()
        m.header.frame_id = "map"
        m.header.stamp = self.get_clock().now().to_msg()
        m.info.resolution = float(self.world.resolution)
        m.info.height, m.info.width = occ.shape
        m.info.origin.orientation.w = 1.0
        m.data = (occ.astype(np.int8) * 100).ravel().tolist()
        self.map_pub.publish(m)

    def on_goal(self, msg):
        if self.pose is None:
            self.get_logger().warn("no pose estimate yet, goal ignored")
            return
        goal = np.array([msg.pose.position.x, msg.pose.position.y])
        pts = self.planner.plan(self.pose[:2], goal)
        if pts is None:
            self.get_logger().error(f"no path to {goal}")
            return
        path = Path()
        path.header.frame_id = "map"
        path.header.stamp = self.get_clock().now().to_msg()
        for a, b in zip(pts, np.vstack([pts[1:], pts[-1:]])):
            p = PoseStamped()
            p.header = path.header
            p.pose.position.x, p.pose.position.y = float(a[0]), float(a[1])
            p.pose.orientation = quat(float(np.arctan2(b[1] - a[1], b[0] - a[0])))
            path.poses.append(p)
        self.path_pub.publish(path)
        length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        self.get_logger().info(f"planned {length:.1f} m to ({goal[0]:.2f}, {goal[1]:.2f})")


def main():
    rclpy.init()
    node = PlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
