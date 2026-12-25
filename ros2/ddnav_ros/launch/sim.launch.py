"""Gazebo warehouse, robot, EKF, planner and controller.

    ros2 launch ddnav_ros sim.launch.py                       # Humble + Fortress, DWA, GUI
    ros2 launch ddnav_ros sim.launch.py headless:=true mission:=true controller:=pure_pursuit
    ros2 launch ddnav_ros sim.launch.py gz:=harmonic          # Jazzy + Harmonic
"""
import os
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

X0, Y0, YAW0 = 2.0, 1.2, 0.0


def bridge_args(gz):
    m = "ignition.msgs" if gz == "fortress" else "gz.msgs"
    return [
        f"/cmd_vel@geometry_msgs/msg/Twist]{m}.Twist",
        f"/odom@nav_msgs/msg/Odometry[{m}.Odometry",
        f"/ground_truth@nav_msgs/msg/Odometry[{m}.Odometry",
        f"/tf@tf2_msgs/msg/TFMessage[{m}.Pose_V",
        f"/joint_states@sensor_msgs/msg/JointState[{m}.Model",
        f"/imu@sensor_msgs/msg/Imu[{m}.IMU",
        f"/scan@sensor_msgs/msg/LaserScan[{m}.LaserScan",
        f"/clock@rosgraph_msgs/msg/Clock[{m}.Clock",
    ]


def setup(context):
    from ddnav.sdf import world_sdf
    from ddnav.world import warehouse

    gz = LaunchConfiguration("gz").perform(context)
    seed = int(LaunchConfiguration("world_seed").perform(context))
    headless = LaunchConfiguration("headless").perform(context).lower() == "true"
    controller = LaunchConfiguration("controller").perform(context)
    policy = LaunchConfiguration("policy").perform(context)
    mission = LaunchConfiguration("mission").perform(context).lower() == "true"
    share = get_package_share_directory("ddnav_ros")

    world_file = os.path.join(tempfile.gettempdir(), f"ddnav_warehouse_{seed}_{gz}.sdf")
    with open(world_file, "w") as f:
        f.write(world_sdf(warehouse(seed), gz))

    exe = ["ign", "gazebo"] if gz == "fortress" else ["gz", "sim"]
    sim_cmd = exe + ["-r", "-v", "2"] + (["-s", "--headless-rendering"] if headless else []) + [world_file]
    sim = ExecuteProcess(cmd=sim_cmd, output="screen")

    urdf = os.path.join(share, "urdf", "ddnav.urdf.xacro")
    description = ParameterValue(Command(["xacro ", urdf, " gz:=", gz]), value_type=str)
    common = {"use_sim_time": True, "world_seed": seed}
    start = {"x0": X0, "y0": Y0, "yaw0": YAW0}

    actions = [
        sim,
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": description, "use_sim_time": True}]),
        Node(package="ros_gz_sim", executable="create", output="screen",
             arguments=["-topic", "robot_description", "-name", "ddnav",
                        "-x", str(X0), "-y", str(Y0), "-z", "0.01", "-Y", str(YAW0)]),
        Node(package="ros_gz_bridge", executable="parameter_bridge", arguments=bridge_args(gz), output="screen"),
        Node(package="ddnav_ros", executable="markers", parameters=[common, start]),
        Node(package="ddnav_ros", executable="ekf", parameters=[common, start]),
        Node(package="ddnav_ros", executable="planner", parameters=[common]),
        Node(package="ddnav_ros", executable="controller", output="screen",
             parameters=[{"use_sim_time": True, "controller": controller, "policy": policy}]),
    ]
    if mission:
        m = Node(package="ddnav_ros", executable="mission", output="screen", parameters=[common, start])
        actions += [m, RegisterEventHandler(OnProcessExit(target_action=m, on_exit=[EmitEvent(event=Shutdown())]))]
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("gz", default_value="fortress", description="fortress (Humble) or harmonic (Jazzy)"),
        DeclareLaunchArgument("world_seed", default_value="3"),
        DeclareLaunchArgument("headless", default_value="false"),
        DeclareLaunchArgument("controller", default_value="dwa", description="pure_pursuit, dwa or rl"),
        DeclareLaunchArgument("policy", default_value="", description="policy.zip for controller:=rl"),
        DeclareLaunchArgument("mission", default_value="false", description="drive a set of goals, then exit"),
        OpaqueFunction(function=setup),
    ])
