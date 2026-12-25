from glob import glob

from setuptools import setup

package = "ddnav_ros"

setup(
    name=package,
    version="0.1.0",
    packages=[package],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package}"]),
        (f"share/{package}", ["package.xml"]),
        (f"share/{package}/launch", glob("launch/*.py")),
        (f"share/{package}/urdf", glob("urdf/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="ROS 2 nodes for the ddnav warehouse robot",
    license="MIT",
    entry_points={
        "console_scripts": [
            "ekf = ddnav_ros.ekf_node:main",
            "markers = ddnav_ros.marker_node:main",
            "planner = ddnav_ros.planner_node:main",
            "controller = ddnav_ros.controller_node:main",
            "mission = ddnav_ros.mission:main",
        ],
    },
)
