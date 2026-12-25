# diffdrive-ekf-navigation

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Tests](https://img.shields.io/badge/tests-20%20passing-brightgreen)
![ROS 2](https://img.shields.io/badge/ROS%202-Humble%20%7C%20Jazzy-22314E)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

A differential drive robot delivering in warehouses it has never seen, where its wheels slip, its gyro drifts, some marker detections are reflections, and people walk the aisles without making way. The robot localises with an EKF, plans with A* and drives with one of three local controllers: pure pursuit with a safety stop, the dynamic window approach, or a reinforcement learning policy trained with PPO. I measure what each part contributes and where each one fails.

Two questions drive it. How much localisation does a classical navigation stack actually need, and does the filter know how uncertain it is? And does a learned local policy beat hand designed ones around people, when all of them are tested on warehouse layouts that none of them saw before? The same estimator, planner and controllers also run as ROS 2 nodes against Gazebo.

![One 104 m inspection tour: true path and where each estimator thinks the robot went](results/tour_map.png)

## Results

**Localisation.** 20 random warehouses, each with a 104 m inspection tour through every aisle (about 250 s). All estimators see the same sensor data on the same drive. Medians over tours, NEES averaged.

| Estimator | Position RMSE | Max error | Heading RMSE | Mean NEES (3 if consistent) | Mean NIS (2 if consistent) |
|---|:-:|:-:|:-:|:-:|:-:|
| Wheel odometry | 3.65 m | 8.31 m | 20.4° | 42.4 | |
| Wheels + gyro | 0.47 m | 1.02 m | 2.7° | 4.8 | |
| EKF with markers | 2.5 cm | 6.4 cm | 0.19° | 46.6 | 2.52 |
| **EKF with markers + wheel scale** | **0.8 cm** | **4.7 cm** | **0.16°** | **2.80** | **2.00** |

For the average of 20 runs, a consistent filter's NEES falls between 2.02 and 4.16 with 95% probability.

**Navigation.** One delivery in each of 60 warehouse layouts that were not used in training, from a random start pose to a goal at least 6 m away. A delivery succeeds if the robot stops within 0.3 m of the true goal. The RL row pools three training seeds (180 deliveries). Brackets give 95% Wilson intervals.

| Controller (EKF + wheel scale) | No people: delivered | Time | 8 people: delivered | Drove into a person | Hit racking |
|---|:-:|:-:|:-:|:-:|:-:|
| Pure pursuit + safety stop | **100%** (94 to 100) | 38.3 s | 68% (56 to 79) | 32% | 0% |
| DWA | **100%** (94 to 100) | 26.0 s | **83%** (72 to 91) | 17% | 0% |
| RL policy (PPO, 3 seeds) | 92% (87 to 95) | **24.5 s** | 56% (49 to 63) | 34% | 9% |

| Localisation used by the controller, no people | Pure pursuit | DWA | RL policy |
|---|:-:|:-:|:-:|
| True pose | 100% | 100% | 91% |
| EKF + wheel scale | 100% | 100% | 92% |
| Wheels + gyro | 75%, 22% at the wrong place | 80%, 20% at the wrong place | 74%, 17% at the wrong place |

Every configuration, the crowd sweep and the per seed RL results are in [`results/summary.md`](results/summary.md).

## What I found

**1. Markers fix the drift, but the filter is only honest once it also estimates the wheel scale.** Wheel odometry alone ends a 104 m tour 8 m off, mostly because a difference of a few tenths of a percent between the two wheel radii slowly bends every straight line. A gyro fixes the heading and brings the error down to about 0.5 m. Range and bearing to markers bring it down to 2.5 cm, but that filter is badly overconfident: a NEES of 46.6 against 3 means its covariance is about 15 times too small. The cause is the radius error both wheels share (about 1%, from payload and tyre wear). It is a constant, so its effect grows linearly with distance, while a filter without a state for it can only model it as white noise, whose effect grows with the square root. Adding the scale factor as a fifth state makes the filter consistent (NEES 2.80 inside the 2.02 to 4.16 band, NIS 2.00) and cuts the error to 8 mm. After one minute of driving, the uncertainty in the gyro bias is down from 0.03 to 0.01°/s, and the uncertainty in the wheel scale from 1% to 0.06%, with the actual errors inside those bounds.

![Position error and NEES over the tour, 20 warehouses](results/localisation_error.png)

![Gyro bias and wheel scale estimates converging to the truth](results/calibration.png)

**2. A chi square gate makes the filter close to immune to reflections.** Reflections are detections in the wrong place that still carry a valid marker ID. Without a gate, 30% reflections push the error from 2.2 cm to 35 cm with every marker in place, and to 2.2 m when only 10% of the markers remain. Rejecting detections whose normalised innovation exceeds the 99% bound keeps the error at 2.4 cm and 13 cm respectively. With few markers, estimating the wheel scale matters most, because the robot dead reckons further between sightings.

| Markers kept | Reflections | EKF, no gate | EKF, gated | EKF, gated, + wheel scale |
|:-:|:-:|:-:|:-:|:-:|
| 100% | 0% | 2.2 cm | 2.2 cm | 0.8 cm |
| 100% | 30% | 35.2 cm | 2.4 cm | 1.0 cm |
| 25% | 30% | 78.3 cm | 6.9 cm | 3.0 cm |
| 10% | 0% | 13.3 cm | 13.4 cm | 5.7 cm |
| 10% | 30% | 218 cm | 13.3 cm | 5.6 cm |

Median RMSE over 10 tours per cell. All twelve cells are in [`results/summary.md`](results/summary.md).

![Position error against marker density and reflection rate](results/landmarks.png)

**3. With the EKF, localisation stops mattering to navigation. Without it, the robot reports success at the wrong place.** Every controller delivers as often on the EKF estimate as on the true pose (100 against 100%, 100 against 100%, 92 against 91%). On wheels and gyro alone, about one delivery in five ends with the robot stopped and reporting arrival 0.3 to 0.7 m from the goal. That is the dangerous kind of failure, because nothing on board notices it.

**4. In an empty warehouse both classical controllers are reliable, and the RL policy is the fastest but clips racking.** DWA and pure pursuit delivered all 60 times. Pure pursuit is the slowest (38.3 s) because it slows down on every curve. The RL policy is 6% quicker than DWA (24.5 against 26.0 s) but hits racking in 7% of unseen layouts.

The first version of pure pursuit timed out in 2 of the 60 layouts. When the start pose left the path off to one side and racking inside the safety field, the robot stopped, and because I computed its turn rate as speed times curvature, it never turned again. A stopped round robot can always turn safely, so it now turns towards the path while the field holds it. I found this while checking the results, added a test for it and reran only the pure pursuit deliveries. The DWA and RL results do not involve that code. It is also the least consistent across training seeds: seed 2 hit racking in 2% of deliveries, seeds 0 and 1 in 10%.

![Outcome of each delivery without people](results/navigation_0people.png)

**5. People walking towards the robot defeat all three controllers, and DWA degrades the least.** With 8 people in the aisles DWA still delivers 83% of the time, pure pursuit 68% and the RL policy 56%. Collisions with people grow with crowd size for every controller, and with 16 people DWA delivers 68%, pure pursuit 60% and the RL policy 39%. A collision counts against the robot only if the robot itself was closing on the person at more than 0.1 m/s. Contacts of any kind, including people walking into a stopped robot, happen in about half of the deliveries with 8 people.

Replaying the 8 person deliveries shows what goes wrong. In 79 to 94% of the contacts the robot caused, the person was walking towards the robot, which was still commanding 0.3 to 0.4 m/s. For pure pursuit, 58% of those contacts happened inside its ±35° safety field. The field stops the robot 0.3 m short of an obstacle, which is enough for a box but not for a person closing at 1 m/s, for whom the stopping distance must cover both speeds. DWA assumes that every lidar point stands still, so its predicted arcs are wrong as soon as someone moves. Two thirds of the contacts caused by the seed 0 RL policy came from the side, outside ±35°. The policies were trained with up to 10 people, yet with only 4 they already collide more often than DWA (20 against 8%).

![Deliveries, collisions and time against the number of people](results/crowd.png)

**6. The RL policy learned the task but stopped improving.** Training success rose to about 70% within 0.8M steps and to 75 to 85% by 3M, with collisions falling from 100% to about 20%. All three seeds level off at the same place. The policy sees two lidar frames, so it can only infer motion from what changed between them. It has no prediction of where a person will be, and neither do the classical controllers. That, not the learning algorithm, is the most likely ceiling for all three.

![RL training success and collisions for three seeds](results/rl_training.png)

![The same delivery with pure pursuit, DWA and the RL policy, 10 people walking](results/delivery.gif)

## Approach

**Warehouse.** [`ddnav/world.py`](ddnav/world.py) builds a 24 × 16 m floor for any seed:

- a loading area 4.5 to 5.5 m deep, with 2 to 4 pallets in it;
- rows of racking 0.9 m deep, separated by aisles 1.7 to 2.3 m wide;
- 1 or 2 cross aisles 1.6 to 2.0 m wide;
- reflective markers on every rack corner and every 4 m along the walls (44 to 56 per layout);
- people who walk back and forth along stretches of aisle at 0.5 to 1.0 m/s, pausing 1 to 4 s at each end.

Ray casting against the racking and the people is exact and vectorised, and a test checks it against ray marching.

**Robot and sensors.** The robot has 5 cm wheels, a 30 cm track and a 20 cm footprint radius. Each wheel is limited to 12 rad/s (0.6 m/s at the rim) and 30 rad/s². When one wheel saturates, both are scaled together, so the turn radius is kept. Motion is integrated exactly for constant wheel speeds at 20 Hz. The wheels slip randomly by 2% of their travel, share a fixed radius error of 1% and each have a further 0.2% of their own. The sensors are:

- **encoders:** 1024 ticks per revolution;
- **gyro:** 0.005 rad/s noise, a bias of about 0.03°/s left after a standstill calibration, which then drifts as a random walk;
- **marker sensor:** range and bearing, 6 m range, ±70° field of view, 3 cm + 1% range noise, 1° bearing noise, 90% detection, 5 Hz;
- **lidar:** 72 beams out to 8 m, 1 cm noise, 20 Hz.

**EKF.** [`ddnav/ekf.py`](ddnav/ekf.py) estimates x, y, heading, gyro bias and the common wheel scale.

- **Prediction:** encoder travel and gyro rate drive a midpoint odometry model. The process noise comes from slip and encoder quantisation, mapped through analytic Jacobians that a test checks against finite differences.
- **Update:** each marker detection gives a range and bearing update in Joseph form, gated at the 99% chi square bound.
- **Presets:** the comparison filters are the same code with states frozen. A filter that does not estimate the scale inflates its process noise by the radius error it ignores, which is the best a filter can do without the extra state.

**Planning.** A* runs on a 0.1 m grid ([`ddnav/planning.py`](ddnav/planning.py)), with the obstacles inflated by the footprint plus 12 cm. Cells near racking cost more, by a factor of 1 + 2 exp(−gap / 0.3 m), so paths keep to the middle of an aisle. A test checks the A* costs against Dijkstra. The grid path is then shortened by line of sight, but only through space at least 0.45 m clear.

**Controllers** ([`ddnav/control.py`](ddnav/control.py), [`ddnav/rl.py`](ddnav/rl.py)). All three follow the same A* path on the estimated pose and sense obstacles with the lidar.

- **Pure pursuit:** cruises at 0.5 m/s with a lookahead that grows with speed. It slows down on curves and near the goal. Like industrial robots, it has a safety field: it slows when something is within 1 m inside ±35° and stops at 0.3 m.
- **DWA** (Fox, Burgard and Thrun, 1997): samples 9 × 21 arcs within the reachable velocity window and simulates each for 1.6 s. Arcs that come within 10 cm of a lidar point, or that could not brake in time, are discarded. The rest are scored on progress towards a point 1.5 m along the path, distance from the path, clearance and speed.
- **RL policy:** an 80 dimensional input made of:
  - the lidar pooled into 36 sectors, and its change since the last step;
  - two points on the path, 0.8 and 2 m ahead;
  - the goal;
  - the wheel speeds.

  It outputs forward speed and turn rate, through the same motor limits. The reward is progress along the path, with small penalties for time, distance from the path and coming closer than 0.3 m to anything, −10 for a collision and +10 for arriving. It was trained with Stable Baselines3 PPO for 3M steps per seed (4 environments, 2048 steps each per update, 128 × 128 networks), on 200 training layouts that share no seed with the 60 test layouts, with 0 to 10 people. It trains on the true pose and is tested on the EKF estimate.

**Evaluation.**
- **Tasks:** each test layout has one fixed delivery, so every controller and estimator faces the same tasks.
- **Outcomes:** a run ends on arrival (the controller stops within 0.2 m of the goal by its own estimate), on touching racking, on driving into a person, or after 30 s plus 8 s for every metre of path. Arrival counts as a success when the true position is within 0.3 m of the goal, and as "wrong place" otherwise.
- **Localisation runs:** the robot drives the tour on the true pose, and every estimator processes the same encoder, gyro and marker data.

## ROS 2 and Gazebo

[`ros2/ddnav_ros`](ros2/ddnav_ros) runs the same Python modules as nodes. The node graph:

```
Gazebo (diff drive, gpu_lidar, IMU, joint states, ground truth)
   │ ros_gz_bridge: /cmd_vel /odom /scan /imu /joint_states /tf /clock /ground_truth
   ├── markers     simulated marker detector on the true pose  → /landmarks
   ├── ekf         encoders + gyro + /landmarks                → /ekf/odom, TF map → odom
   ├── planner     A* on the known map, from /goal_pose        → /plan, /map
   ├── controller  pure_pursuit | dwa | rl on /ekf/odom, /scan → /cmd_vel, /goal_reached
   └── mission     sends goals, scores each against ground truth, exits
```

- **Robot description:** the URDF ([`urdf/ddnav.urdf.xacro`](ros2/ddnav_ros/urdf/ddnav.urdf.xacro)) has the same dimensions, lidar layout and gyro noise as the Python model.
- **World:** [`ddnav/sdf.py`](ddnav/sdf.py) writes the same generated warehouse out as a Gazebo world.
- **Gazebo versions:** a launch argument switches between Gazebo Fortress (ROS 2 Humble) and Harmonic (Jazzy).
- **Marker detector:** Gazebo has no reflector detector, so the markers node plays that sensor from the true pose, with the same field of view, occlusion, noise and reflections as the Python study. The EKF never sees the true pose.

```bash
colcon build --symlink-install && source install/setup.bash
export PYTHONPATH=/path/to/diffdrive-ekf-navigation:$PYTHONPATH
ros2 launch ddnav_ros sim.launch.py controller:=dwa               # Humble + Fortress, with the GUI
ros2 launch ddnav_ros sim.launch.py headless:=true mission:=true  # drive three goals, score them and exit
```

**Status.** The package has only been checked offline so far: every node compiles, the URDF and the generated worlds parse, and the library underneath it is tested. It has not yet been run in Gazebo. [`gazebo_colab.ipynb`](gazebo_colab.ipynb) installs ROS 2 and Gazebo on a Colab machine, builds the package and runs the mission headless with DWA and with pure pursuit.

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q
python run.py all                       # everything below, then the figures and results/summary.md
python run.py localisation --maps 20    # 20 tours, about 2 minutes on 4 cores
python run.py train --seeds 0 1 2       # RL policies, about 30 minutes per seed on 4 cores
python run.py navigation                # 1800 deliveries, about 8 minutes
python run.py crowd                     # 1500 deliveries, about 7 minutes
```

Finished experiments are kept and skipped on a rerun (`--force` redoes them), and RL training resumes from its last checkpoint. Everything runs on the CPU. [`colab.ipynb`](colab.ipynb) runs the whole study on Google Colab with results on Google Drive.

## Repository

```
ddnav/
  world.py        warehouse generator, people, ray casting, clearance
  robot.py        diff drive kinematics, motor limits, slip, encoders
  sensors.py      gyro with bias, marker range and bearing, lidar
  ekf.py          5 state EKF with gating, NEES, estimator presets
  planning.py     A* with clearance cost, Dijkstra check, line of sight smoothing
  control.py      path tracking, pure pursuit with safety field, DWA
  rl.py           Gymnasium environment, PPO training, policy as a controller
  nav.py          the robot's loop: plan, sense, estimate, act, score
  experiments.py  localisation, marker sweep, navigation and crowd experiments, statistics
  plots.py        figures and the animation
  sdf.py          Gazebo world export
ros2/ddnav_ros/   ROS 2 package: nodes, launch file, URDF
tests/            20 tests: exact integration, ray casting, A* optimality, Jacobians, filter consistency, gating, the full loop
results/          JSON results, figures, summary.md, the three trained policies
run.py            experiment entry point
rerun_pure_pursuit.py   reran the pure pursuit deliveries after the deadlock fix
```

## Limitations

- The people follow fixed paths and never react. Real people do give way, so the collision numbers here are a worst case. Treating people as moving obstacles is the clear next step for all three controllers.
- The markers have known IDs and known positions. There is no mapping and no data association problem.
- One test delivery per layout. 60 layouts give success intervals about ±10 points wide, so the gaps between DWA and the others with people are clear, but small differences are not.
- The RL policy was trained on the true pose and with a fixed reward. A different reward, a longer history of scans or more training might change the comparison.
- The ROS 2 package has not been run in Gazebo yet (see above).

## References

- Hart, Nilsson and Raphael, A Formal Basis for the Heuristic Determination of Minimum Cost Paths, IEEE Trans. SSC, 1968
- Coulter, Implementation of the Pure Pursuit Path Tracking Algorithm, CMU-RI-TR-92-01, 1992
- Fox, Burgard and Thrun, The Dynamic Window Approach to Collision Avoidance, IEEE Robotics and Automation Magazine, 1997
- Bar-Shalom, Li and Kirubarajan, Estimation with Applications to Tracking and Navigation, Wiley, 2001
- Thrun, Burgard and Fox, Probabilistic Robotics, MIT Press, 2005
- Schulman et al., Proximal Policy Optimization Algorithms, arXiv:1707.06347, 2017
- Raffin et al., Stable-Baselines3, JMLR, 2021
- Macenski et al., Robot Operating System 2: Design, Architecture, and Uses in the Wild, Science Robotics, 2022

## License

MIT

Shah Nawaz Ali Asghar · shahnawazaliasghar@gmail.com
