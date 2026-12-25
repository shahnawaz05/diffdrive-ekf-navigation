"""Write a generated warehouse out as a Gazebo world, so the simulator and the Python study use the
same racking and markers."""
from __future__ import annotations

from .world import World

HEIGHT = {"wall": 2.5, "rack": 2.0, "pallet": 1.0}


def _box(name, x0, y0, x1, y1, h, rgb):
    cx, cy, sx, sy = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    colour = " ".join(f"{c:.2f}" for c in rgb)
    geom = f"<geometry><box><size>{sx:.3f} {sy:.3f} {h:.3f}</size></box></geometry>"
    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{cx:.3f} {cy:.3f} {h / 2:.3f} 0 0 0</pose>
      <link name="link">
        <collision name="c">{geom}</collision>
        <visual name="v">{geom}
          <material><ambient>{colour} 1</ambient><diffuse>{colour} 1</diffuse></material>
        </visual>
      </link>
    </model>"""


def _marker(i, x, y):
    # visual only: a reflector strip, so it never blocks the lidar
    return f"""
    <model name="marker_{i}">
      <static>true</static>
      <pose>{x:.3f} {y:.3f} 0.6 0 0 0</pose>
      <link name="link">
        <visual name="v">
          <geometry><cylinder><radius>0.03</radius><length>0.3</length></cylinder></geometry>
          <material><ambient>1 0.7 0 1</ambient><diffuse>1 0.7 0 1</diffuse><emissive>0.6 0.4 0 1</emissive></material>
        </visual>
      </link>
    </model>"""


def world_sdf(world: World, gazebo="fortress", name="warehouse"):
    """gazebo: 'fortress' (ROS 2 Humble) or 'harmonic' (ROS 2 Jazzy); the plugin names differ."""
    if gazebo == "fortress":
        lib, ns = "ignition-gazebo-{}-system", "ignition::gazebo::systems::{}"
    else:
        lib, ns = "gz-sim-{}-system", "gz::sim::systems::{}"

    def plugin(f, n, body=""):
        return f'    <plugin filename="{lib.format(f)}" name="{ns.format(n)}">{body}</plugin>'

    models = []
    for i, (x0, y0, x1, y1) in enumerate(world.rects):
        thin = min(x1 - x0, y1 - y0) <= 0.25
        big = max(x1 - x0, y1 - y0) > 2.0
        kind = "wall" if thin else ("rack" if big else "pallet")
        rgb = {"wall": (0.75, 0.75, 0.78), "rack": (0.20, 0.35, 0.65), "pallet": (0.55, 0.40, 0.25)}[kind]
        models.append(_box(f"{kind}_{i}", x0, y0, x1, y1, HEIGHT[kind], rgb))
    for i, (x, y) in enumerate(world.landmarks):
        models.append(_marker(i, x, y))
    plugins = "\n".join([
        plugin("physics", "Physics"),
        plugin("user-commands", "UserCommands"),
        plugin("scene-broadcaster", "SceneBroadcaster"),
        plugin("sensors", "Sensors", "<render_engine>ogre2</render_engine>"),
        plugin("imu", "Imu"),
    ])
    return f"""<?xml version="1.0"?>
<sdf version="1.8">
  <world name="{name}">
    <physics name="1ms" type="ignored">
      <max_step_size>0.002</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
{plugins}
    <light type="directional" name="sun">
      <cast_shadows>false</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse>
      <direction>-0.3 0.2 -0.9</direction>
    </light>
    <model name="floor">
      <static>true</static>
      <link name="link">
        <collision name="c"><geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
          <surface><friction><ode><mu>0.9</mu><mu2>0.9</mu2></ode></friction></surface>
        </collision>
        <visual name="v"><geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
          <material><ambient>0.6 0.6 0.6 1</ambient><diffuse>0.6 0.6 0.6 1</diffuse></material>
        </visual>
      </link>
    </model>{"".join(models)}
  </world>
</sdf>
"""
