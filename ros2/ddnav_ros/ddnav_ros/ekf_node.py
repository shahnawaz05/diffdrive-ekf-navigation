"""EKF localisation: wheel encoders and gyro for prediction, marker range and bearing for correction.

Publishes the estimate on /ekf/odom (frame map) and the map -> odom transform, so that the wheel
odometry from the drive (odom -> base_footprint) stays continuous while the map frame is corrected.
"""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray
from tf2_ros import TransformBroadcaster

from ddnav.ekf import PRESETS, PoseEKF
from ddnav.nav import Setup
from ddnav.world import warehouse

from .common import compose, inverse, pose_of, quat


class EkfNode(Node):
    def __init__(self):
        super().__init__("ekf")
        self.declare_parameter("world_seed", 3)
        self.declare_parameter("estimator", "ekf+scale")
        self.declare_parameter("x0", 2.0)
        self.declare_parameter("y0", 1.2)
        self.declare_parameter("yaw0", 0.0)
        self.declare_parameter("left_joint", "left_wheel_joint")
        self.declare_parameter("right_joint", "right_wheel_joint")
        gp = lambda n: self.get_parameter(n).value
        self.setup = Setup()
        world = warehouse(gp("world_seed"))
        pose0 = (gp("x0"), gp("y0"), gp("yaw0"))
        self.ekf = PoseEKF(PRESETS[gp("estimator")], self.setup.robot, self.setup.gyro, self.setup.marks,
                           world.landmarks, pose0)
        self.joints = (gp("left_joint"), gp("right_joint"))
        self.wheel_pos = None
        self.last_ticks = None
        self.rates = []
        self.frames = []
        self.odom_pose = None
        self.pub = self.create_publisher(Odometry, "ekf/odom", 10)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(JointState, "joint_states", self.on_joints, 20)
        self.create_subscription(Imu, "imu", self.on_imu, 50)
        self.create_subscription(Float64MultiArray, "landmarks", self.on_marks, 10)
        self.create_subscription(Odometry, "odom", self.on_odom, 20)
        self.create_timer(self.setup.robot.dt, self.tick)

    def on_joints(self, msg):
        try:
            i, j = msg.name.index(self.joints[0]), msg.name.index(self.joints[1])
        except ValueError:
            return
        self.wheel_pos = np.array([msg.position[i], msg.position[j]])

    def on_imu(self, msg):
        self.rates.append(msg.angular_velocity.z)

    def on_marks(self, msg):
        d = np.asarray(msg.data).reshape(-1, 3)
        self.frames.append((d[:, 0].astype(int), d[:, 1:]))

    def on_odom(self, msg):
        self.odom_pose = pose_of(msg)

    def tick(self):
        if self.wheel_pos is None:
            return
        n = self.setup.robot.encoder_ticks
        ticks = np.floor(self.wheel_pos / (2 * math.pi) * n).astype(np.int64)
        if self.last_ticks is None:
            self.last_ticks = ticks
            return
        d, self.last_ticks = ticks - self.last_ticks, ticks
        rate = float(np.mean(self.rates)) if self.rates else 0.0
        self.rates.clear()
        self.ekf.predict(d, rate)
        for ids, z in self.frames:
            self.ekf.update(ids, z)
        self.frames.clear()
        self.publish()

    def publish(self):
        now = self.get_clock().now().to_msg()
        x = self.ekf.x
        m = Odometry()
        m.header.stamp, m.header.frame_id, m.child_frame_id = now, "map", "base_footprint"
        m.pose.pose.position.x, m.pose.pose.position.y = float(x[0]), float(x[1])
        m.pose.pose.orientation = quat(float(x[2]))
        cov = np.zeros((6, 6))
        idx = [0, 1, 5]
        cov[np.ix_(idx, idx)] = self.ekf.P[:3, :3]
        m.pose.covariance = cov.ravel().tolist()
        self.pub.publish(m)
        if self.odom_pose is not None:
            map_odom = compose(x[:3], inverse(self.odom_pose))
            t = TransformStamped()
            t.header.stamp, t.header.frame_id, t.child_frame_id = now, "map", "odom"
            t.transform.translation.x, t.transform.translation.y = float(map_odom[0]), float(map_odom[1])
            t.transform.rotation = quat(float(map_odom[2]))
            self.tf.sendTransform(t)


def main():
    rclpy.init()
    node = EkfNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
