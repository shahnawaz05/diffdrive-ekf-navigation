"""Writes gazebo_colab.ipynb: installs ROS 2 and Gazebo on a Colab VM, builds ros2/ddnav_ros and drives
the robot through a mission headless, with every source file embedded in the notebook.

Run it after changing the code: python build_gazebo_colab.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = sorted([*HERE.glob("ddnav/*.py"), *[p for p in (HERE / "ros2").rglob("*") if p.is_file()]])


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


files = {str(p.relative_to(HERE)).replace("\\", "/"): p.read_text(encoding="utf-8") for p in SOURCES}

ENV = "source /content/ros_env.sh && source /opt/ros/$DISTRO/setup.bash"

cells = [
    md("# ddnav in Gazebo (headless)\n\n"
       "Installs ROS 2 (Humble with Gazebo Fortress on Ubuntu 22.04, Jazzy with Gazebo Harmonic on 24.04), "
       "builds the `ddnav_ros` package and runs the warehouse mission twice, with DWA and with pure pursuit. "
       "No GPU is needed.\n\n**Runtime > Run all**, about 15 minutes, most of it apt. "
       "Paste the output of the last cell back into the chat."),
    code("!head -4 /etc/os-release; nproc; /usr/bin/python3 --version"),
    code("# the source code, written into the VM\n"
         "import os\n"
         f"FILES = {json.dumps(files, indent=0)}\n"
         "for path, text in FILES.items():\n"
         "    p = os.path.join('/content/ddnav', path)\n"
         "    os.makedirs(os.path.dirname(p), exist_ok=True)\n"
         "    open(p, 'w').write(text)\n"
         "print(len(FILES), 'files written')"),
    code("%%bash\n"
         "set -e\n"
         ". /etc/os-release\n"
         "case \"$VERSION_CODENAME\" in\n"
         "  jammy) DISTRO=humble; GZ=fortress; ROSPY=python3.10;;\n"
         "  noble) DISTRO=jazzy; GZ=harmonic; ROSPY=python3.12;;\n"
         "  *) echo \"no ROS 2 binaries for $VERSION_CODENAME\"; exit 1;;\n"
         "esac\n"
         "echo \"export DISTRO=$DISTRO GZ=$GZ\" > /content/ros_env.sh\n"
         "export DEBIAN_FRONTEND=noninteractive\n"
         "apt-get update -qq\n"
         "apt-get install -y -qq curl gnupg lsb-release software-properties-common > /dev/null\n"
         "add-apt-repository -y universe > /dev/null\n"
         "curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg\n"
         "echo \"deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] "
         "http://packages.ros.org/ros2/ubuntu $VERSION_CODENAME main\" > /etc/apt/sources.list.d/ros2.list\n"
         "apt-get update -qq\n"
         "apt-get install -y -qq ros-$DISTRO-ros-base ros-$DISTRO-ros-gz ros-$DISTRO-xacro "
         "ros-$DISTRO-robot-state-publisher python3-colcon-common-extensions python3-numpy python3-scipy > /dev/null\n"
         "# ROS scripts start with #!/usr/bin/python3; Colab may point that at a newer Python than ROS was built for\n"
         "if [ \"$(readlink -f /usr/bin/python3)\" != \"/usr/bin/$ROSPY\" ]; then\n"
         "  echo \"pointing /usr/bin/python3 at $ROSPY for ROS\"\n"
         "  ln -sf /usr/bin/$ROSPY /usr/bin/python3\n"
         "fi\n"
         "echo \"installed ROS 2 $DISTRO with Gazebo $GZ\""),
    code("%%bash\n"
         f"{ENV}\n"
         "mkdir -p /content/ws/src && ln -sfn /content/ddnav/ros2/ddnav_ros /content/ws/src/ddnav_ros\n"
         "cd /content/ws && colcon build --symlink-install 2>&1 | tail -3\n"
         "source install/setup.bash\n"
         "export PYTHONPATH=/content/ddnav:$PYTHONPATH\n"
         "xacro src/ddnav_ros/urdf/ddnav.urdf.xacro gz:=$GZ > /tmp/ddnav.urdf && echo \"urdf: $(grep -c '<link' /tmp/ddnav.urdf) links\"\n"
         "python3 -c \"import ddnav.world as w; print('ddnav ok,', len(w.warehouse(3).landmarks), 'markers')\"\n"
         "ros2 pkg executables ddnav_ros"),
    code("%%bash\n"
         f"{ENV} && source /content/ws/install/setup.bash\n"
         "export PYTHONPATH=/content/ddnav:$PYTHONPATH\n"
         "cd /content\n"
         "for C in dwa pure_pursuit; do\n"
         "  rm -f /tmp/ddnav_mission.json\n"
         "  timeout 1200 ros2 launch ddnav_ros sim.launch.py gz:=$GZ headless:=true mission:=true controller:=$C "
         "> /content/launch_$C.log 2>&1 || true\n"
         "  cp /tmp/ddnav_mission.json /content/mission_$C.json 2>/dev/null || echo \"no mission result for $C\"\n"
         "  echo \"== $C: $(grep -c . /content/launch_$C.log) log lines\"\n"
         "done"),
    code("# paste this output back into the chat\n"
         "import json, os, re\n"
         "for c in ['dwa', 'pure_pursuit']:\n"
         "    print('=' * 20, c)\n"
         "    log = open(f'/content/launch_{c}.log').read().splitlines()\n"
         "    keep = [l for l in log if re.search(r'mission|goal|planned|ground truth|following|WARN|ERROR|rror|died|Traceback', l)]\n"
         "    print('\\n'.join(keep[-40:]))\n"
         "    f = f'/content/mission_{c}.json'\n"
         "    if os.path.exists(f):\n"
         "        for r in json.load(open(f)):\n"
         "            print(r)\n"
         "    else:\n"
         "        print('--- last 30 log lines ---')\n"
         "        print('\\n'.join(log[-30:]))"),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
                                    "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
(HERE / "gazebo_colab.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"gazebo_colab.ipynb written with {len(files)} embedded files")
