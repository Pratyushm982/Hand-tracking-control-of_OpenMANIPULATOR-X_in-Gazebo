# Hand-operated OpenMANIPULATOR-X in Gazebo

Control a simulated ROBOTIS OpenMANIPULATOR-X with one hand in front of an ordinary webcam. You point at a cube and close your hand; the robot works out which cube you mean, picks it up by itself, and puts it down when you open your hand.

This is *shared autonomy*: the person decides, the robot does the precise part. The fist / open-hand idea is inspired by [research on the Spot robot arm](https://arxiv.org/abs/2508.14994), and guessing the goal by [Javdani et al.](https://arxiv.org/abs/1706.00155)

Everything runs in simulation. The only hardware is the webcam.

## How to control it

The cubes and the bowl are drawn on top of your webcam picture, so you put your hand over them.

| You do | The robot does |
|---|---|
| Move your hand left / right | Moves left / right |
| Raise / lower your hand | Reaches further away / comes closer |
| Hold your hand over a cube | Marks it in yellow and leans towards it |
| Close your hand (fist or pinch) | Lines up, lowers, grips, lifts and checks that it holds the cube |
| Open your hand over the bowl | Places the cube in a free spot |

Keys in the camera window: `c` move the table to your hand, `r` reset the cubes, `h` home, `g` robot help off / on, `space` hold, `q` quit.

## How it works

1. **See:** MediaPipe finds the hand in each webcam frame (Windows).
2. **Send:** the position and open / closed state go to ROS 2 in WSL2 over UDP, with clock sync.
3. **Smooth:** a median and a One Euro filter, and a lock while the hand is still.
4. **Decide:** `teleop_core/brain.py` guesses the cube and runs the grab or the placing.
5. **Move:** closed-form inverse kinematics and a speed- and acceleration-limited follower drive the official ROBOTIS controllers in Gazebo.

If the hand disappears, the arm stops where it is. A grab that has already begun is finished.

## Setup

Needs Windows 11 with WSL2 (Ubuntu 24.04) and [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html). Turn on mirrored networking so Windows and WSL can talk over `127.0.0.1`: put this in `%UserProfile%\.wslconfig`, then run `wsl --shutdown`.

```ini
[wsl2]
networkingMode=mirrored
```

Clone the repo on Windows:

```powershell
git clone https://github.com/Pratyushm982/Hand-tracking-control-of_OpenMANIPULATOR-X_in-Gazebo.git openx-hand
cd openx-hand
```

**Windows** (tracker), from the repo root, Python 3.12 or newer:

```powershell
py -m venv .venv-win
.venv-win\Scripts\pip install -r tracker\requirements.txt
.venv-win\Scripts\pip install -e teleop_core -e tracker
.venv-win\Scripts\python tracker\models\download_models.py
```

**WSL** (robot), from the same folder (`/mnt/<drive>/...`):

```bash
sudo apt install ros-dev-tools
mkdir -p ~/openx_ws/src
for r in DynamixelSDK dynamixel_interfaces dynamixel_hardware_interface open_manipulator; do
  git clone -b jazzy https://github.com/ROBOTIS-GIT/$r.git ~/openx_ws/src/$r
done
bash tools/wsl_link_workspace.sh
source /opt/ros/jazzy/setup.bash
cd ~/openx_ws
sudo rosdep init    # once per machine
rosdep update
rosdep install --from-paths src -y --ignore-src
colcon build --symlink-install --parallel-workers 1
```

The one-worker build is slower but keeps a laptop usable. Gazebo Harmonic is installed by `rosdep`.

## Run

In WSL, from the repo root, in two terminals (run `source tools/wsl_env.sh` first in each):

```bash
bash tools/sim_guard.sh --max-mb 3000 -- ros2 launch openx_teleop_gazebo sim.launch.py headless:=false
ros2 launch openx_hand_teleop teleop.launch.py
```

`sim_guard.sh` runs the simulation at low priority and stops it if it uses too much memory. Then on Windows:

```powershell
.venv-win\Scripts\python -m hand_tracker --dest 127.0.0.1:5005
```

Timed tries: add `trials:=10 practice:=2 session_tag:=phase8_tries` to the second command, then summarise them with `python tools/analyze_session.py data/trials --summary --figures docs/figures`.

Tests: `.venv-win\Scripts\python -m pytest teleop_core/tests tracker/tests`

Demo video (camera and Gazebo side by side, no screen recorder): with the Gazebo window open, run `python tools\demo_video.py grab` in a second Windows terminal while the tracker runs, stop it by creating the file `data\demo\stop`, then run `python tools\demo_video.py join`. Use the `.venv-win` Python.

## Results

One person, 10 timed tries of putting the red cube in the bowl, with the robot's help on, then 5 with it off:

| | |
|---|---|
| Success | 9 of 10 |
| Time per try | 10.8 s median |
| With the robot's help off | 5 of 5, 14.8 s median |
| Camera frame to robot joints | about 87 ms median |
| Gripper, commanded vs reached | 3.4 mm median |

![Time per try](docs/figures/task_time.png)

Method, graphs, the filter comparison and the limits of these numbers: [docs/results.md](docs/results.md).

## Layout

| Folder | What it holds |
|---|---|
| `teleop_core/` | Pure-Python logic: kinematics, filters, brain, safety, tries, logging |
| `tracker/` | Windows webcam tracker and its window |
| `ros_ws/src/` | ROS 2 packages: the teleop node and the Gazebo pick-and-place world |
| `tools/` | Checks, a simulated hand, and the analysis scripts |
| `docs/` | Results and figures |

## Credits

Robot description, controllers and launch files come from [ROBOTIS open_manipulator](https://github.com/ROBOTIS-GIT/open_manipulator) (Apache-2.0). The inverse kinematics is ported from [openmanipulator-x-digital-twin](https://github.com/Pratyushm982/openmanipulator-x-digital-twin) (MIT).
