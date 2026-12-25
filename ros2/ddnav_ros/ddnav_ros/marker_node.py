"""Stands in for the marker detector. Gazebo has no reflector or fiducial detector, so this node takes
the true pose from the simulator and produces range and bearing detections with the same field of
view, occlusion, noise, misses and reflections as ddnav.sensors.LandmarkSensor."""
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from ddnav.sensors import LandmarkSensor, LandmarkSpec
from ddnav.world import warehouse

from .common import compose, pose_of, quat


class MarkerNode(Node):
    def __init__(self):
        super().__init__("markers")
        self.declare_parameter("world_seed", 3)
        self.declare_parameter("outlier_rate", 0.0)
        self.declare_parameter("rate", 5.0)
        self.declare_parameter("x0", 2.0)
        self.declare_parameter("y0", 1.2)
        self.declare_parameter("yaw0", 0.0)
        gp = lambda n: self.get_parameter(n).value
        self.world = warehouse(gp("world_seed"))
        self.sensor = LandmarkSensor(LandmarkSpec(outlier_rate=gp("outlier_rate")), np.random.default_rng(0))
        self.spawn = np.array([gp("x0"), gp("y0"), gp("yaw0")])
        self.offset = None
        self.truth = None
        self.pub = self.create_publisher(Float64MultiArray, "landmarks", 10)
        self.truth_pub = self.create_publisher(Odometry, "truth", 10)
        self.create_subscription(Odometry, "ground_truth", self.on_truth, 20)
        self.create_timer(1.0 / gp("rate"), self.tick)

    def on_truth(self, msg):
        p = pose_of(msg)
        if self.offset is None:
            # some Gazebo versions report this pose from where the model was spawned
            rel = np.linalg.norm(p[:2]) < 0.05 and np.linalg.norm(self.spawn[:2]) > 0.5
            self.offset = self.spawn if rel else np.zeros(3)
            self.get_logger().info(f"ground truth is {'relative to the spawn pose' if rel else 'in world coordinates'}")
        self.truth = compose(self.offset, p) if np.any(self.offset) else p
        out = Odometry()
        out.header = msg.header
        out.header.frame_id = "map"
        out.pose.pose.position.x, out.pose.pose.position.y = float(self.truth[0]), float(self.truth[1])
        out.pose.pose.orientation = quat(float(self.truth[2]))
        self.truth_pub.publish(out)

    def tick(self):
        if self.truth is None:
            return
        ids, z = self.sensor.measure(self.world, self.truth)
        m = Float64MultiArray()
        m.data = np.column_stack([ids, z]).ravel().tolist() if len(ids) else []
        self.pub.publish(m)


def main():
    rclpy.init()
    node = MarkerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
