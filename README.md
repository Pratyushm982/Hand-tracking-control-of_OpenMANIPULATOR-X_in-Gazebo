<h1 align="center">Hand-operated OpenMANIPULATOR-X in Gazebo</h1>

<h4 align="center">Pick up cubes with a simulated robot arm using one hand and an ordinary webcam.</h4>

<p align="center">
  <img src="https://img.shields.io/badge/ROS_2-Jazzy-blue.svg" alt="ROS 2 Jazzy">
  <img src="https://img.shields.io/badge/Gazebo-Harmonic-orange.svg" alt="Gazebo Harmonic">
  <img src="https://img.shields.io/badge/Python-3.12%2B-blue.svg" alt="Python 3.12 or newer">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License"></a>
</p>

<p align="center">
  <a href="#summary">Summary</a> •
  <a href="#key-features">Key Features</a> •
  <a href="#how-to-use">How To Use</a> •
  <a href="#how-it-works">How It Works</a> •
  <a href="#results">Results</a> •
  <a href="#project-structure">Project Structure</a> •
  <a href="#license">License</a>
</p>

<p align="center">
  <img src="docs/images/gazebo_placing.png" alt="The simulated arm placing the red cube in the bowl" width="49%">
  <img src="docs/images/gazebo_bowl.png" alt="All three cubes in the bowl" width="49%">
</p>

## Summary

You move your hand in front of a webcam and a ROBOTIS OpenMANIPULATOR-X in Gazebo follows it. Close your hand and the arm picks up a cube; open it over the bowl and the arm puts it down. The person decides what to do and the robot does the precise part (*shared autonomy*). Everything is simulated; the only hardware is the webcam.

## Key Features

* **One hand, no gloves or markers**: MediaPipe finds the hand in a normal webcam picture.
* **Point by moving**: the cubes and bowl are drawn over your picture, so you put your hand on what you want.
* **Close to grab, open to place**: a fist or a pinch picks the cube up.
* **Help you can switch off**: press `g` to aim entirely by yourself.
* **Safe when the hand is lost**: the arm stops where it is.
* **Measured**: timed tries, delay, accuracy and a filter comparison, with scripts to repeat them.

## How To Use

You'll need Windows 11 with WSL2 (Ubuntu 24.04), [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html) inside it, Python 3.12 or newer on Windows, [Git](https://git-scm.com) and a webcam.

**1. Let Windows and WSL talk.** Put this in `%UserProfile%\.wslconfig`, then run `wsl --shutdown`:

```ini
[wsl2]
networkingMode=mirrored
```

**2. Windows (the tracker)**, in PowerShell:

```powershell
git clone https://github.com/Pratyushm982/Hand-tracking-control-of_OpenMANIPULATOR-X_in-Gazebo.git openx-hand
cd openx-hand
py -m venv .venv-win
.venv-win\Scripts\pip install -r tracker\requirements.txt
.venv-win\Scripts\pip install -e teleop_core -e tracker
.venv-win\Scripts\python tracker\models\download_models.py
```

**3. WSL (the robot)**, from the same folder (`/mnt/<drive>/...`):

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

One build worker is slower but keeps a laptop usable. `rosdep` installs Gazebo Harmonic.

**4. Run.** In two WSL terminals, from the repo folder, run `source tools/wsl_env.sh` in each, then one of these in each:

```bash
bash tools/sim_guard.sh --max-mb 3000 -- ros2 launch openx_teleop_gazebo sim.launch.py headless:=false
```

```bash
ros2 launch openx_hand_teleop teleop.launch.py
```

Then on Windows:

```powershell
.venv-win\Scripts\python -m hand_tracker --dest 127.0.0.1:5005
```

### Controls

| You do | The robot does |
|---|---|
| Move your hand left or right | Moves left or right |
| Raise or lower your hand | Reaches further away or comes closer |
| Hold your hand over a cube | Marks it in yellow and leans towards it |
| Close your hand (fist or pinch) | Lines up, lowers, grips and lifts |
| Open your hand over the bowl | Places the cube in a free spot |

Keys in the camera window: `c` move the table to your hand, `r` reset the cubes, `h` home, `g` robot help off or on, `space` hold, `q` quit.

### Extras

* **Tests:** `.venv-win\Scripts\python -m pytest teleop_core/tests tracker/tests`
* **Timed tries:** add `trials:=10 practice:=2 session_tag:=phase8_tries` to the teleop command.
* **Demo video:** while the tracker runs, run `.venv-win\Scripts\python tools\demo_video.py grab` in a second PowerShell window. Afterwards create the file `data\demo\stop`, then run the same script with `join`.

## How It Works

1. **See:** the Windows tracker finds the hand in each frame.
2. **Send:** its position and open or closed state go to ROS 2 in WSL over UDP, with clock sync.
3. **Smooth:** a median and a One Euro filter, and a lock while the hand is still.
4. **Decide:** [`brain.py`](teleop_core/teleop_core/brain.py) guesses which cube you mean and runs the grab or the placing.
5. **Move:** closed-form inverse kinematics and a speed- and acceleration-limited follower drive the official ROBOTIS controllers.

## Results

One person (the developer), putting the red cube in the bowl:

| | Robot help on | Robot help off |
|---|---|---|
| Successful tries | 9 of 10 | 5 of 5 |
| Time per try (median) | 10.8 s | 14.8 s |

Camera frame to robot joints takes about 87 ms (median), and the gripper stays within 3.4 mm (median) of where it was told to go. The method, graphs and limits of these numbers are in [docs/results.md](docs/results.md).

## Project Structure

```
openx-hand/
├── teleop_core/          # pure-Python logic: kinematics, filters, brain, safety, logging
├── tracker/              # Windows webcam tracker and its window
├── ros_ws/src/
│   ├── openx_hand_teleop/    # ROS 2 nodes: UDP bridge and teleop
│   └── openx_teleop_gazebo/  # Gazebo pick-and-place world and launch file
├── tools/                # checks, simulated hand, analysis and demo video scripts
└── docs/                 # results, graphs and pictures
```

## Documentation

* **[Results](docs/results.md)**: how the numbers were measured, the filter comparison and the safety checks.

## Credits

- [ROBOTIS open_manipulator](https://github.com/ROBOTIS-GIT/open_manipulator) (Apache-2.0): robot description, controllers and the base of the launch file.
- [openmanipulator-x-digital-twin](https://github.com/Pratyushm982/openmanipulator-x-digital-twin) (MIT): inverse kinematics and motion limiting.
- [Javdani et al., shared autonomy](https://arxiv.org/abs/1706.00155): guessing the goal.
- [Research on the Spot robot arm](https://arxiv.org/abs/2508.14994): the fist and open-hand idea.

## License

MIT, see [LICENSE](LICENSE). Files based on ROBOTIS code keep their Apache-2.0 headers.
