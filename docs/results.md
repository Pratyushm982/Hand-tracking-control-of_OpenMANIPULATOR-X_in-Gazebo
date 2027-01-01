# Results

Measured on 1 January 2027 on one laptop (Windows 11, built-in webcam, ROS 2 Jazzy and Gazebo Harmonic in WSL2), with one person: the developer. Everything is simulated except the hand.

## In short

| What | Result |
|---|---|
| Red cube put in the bowl | **9 of 10** tries (95 % interval 60-98 %) |
| Time per successful try | **10.8 s** median (8.5-12.2 s) |
| Same task with the robot's help off | 5 of 5, **14.8 s** median |
| System delay, camera frame to robot joints | **about 87 ms** median |
| Gripper position, commanded vs reached | **3.4 mm** median, 8.2 mm for 95 % of the time |

## The task

One try: from wherever the robot is, move over the red cube, close the hand, carry the cube to the bowl, open the hand. The robot's help was on: it guesses the cube, and lines up, lowers, grips and lifts by itself.

- 5 practice tries came first and are left out. All 5 succeeded. Two were planned; pressing a key in the pause repeated the second one, which is fixed now.
- The clock starts when the cubes are back, the robot is free and the hand is seen. It stops when the cube lies in the bowl and has been let go.
- Every started try counts. Giving up, or more than 3 minutes, is a miss.

![Time per try](figures/task_time.png)

## Robot help on and off

With the help off, the robot does not guess the cube or lean towards it: closing the hand grabs straight below the gripper, so aiming is the person's job. Lowering, gripping and lifting are still automatic.

| | Help on | Help off |
|---|---|---|
| Tries that succeeded | 9 of 10 | 5 of 5 |
| Time per successful try, median | 10.8 s | 14.8 s |
| Fastest to slowest | 8.5-12.2 s | 10.4-19.5 s |
| Grabs needed for the successful tries | 9 for 9 | 6 for 5 |

- The help saved about 4 seconds a try. It did not change the success rate here.
- Five tries are too few to say more than that.
- The help-off tries came afterwards, so the person had more practice by then. That favours help off.
- One practice try without help was given up after 26 s.

**The one miss:** in try 2 the restart key was pressed 0.9 s after the clock started, out of habit, so the try was given up before anything happened. By the rules set beforehand it counts as a miss. In the other 9 tries the cube ended up in the bowl; the last 8 were in a row.

![One try from above](figures/path.png)

The hand does not point exactly at the cube. The robot corrects that, which is the point of the help.

## Delay

![Delay](figures/latency.png)

| Step | Median | 95 % below |
|---|---|---|
| Camera frame read to robot computer (includes finding the hand) | 15.8 ms | 30.7 ms |
| Waiting for the next control step (50 per second) | 10.3 ms | 18.9 ms |
| Command to simulated joints | 60 ms | 60 ms |
| **System delay** | **87 ms** | **103 ms** |
| Hand moves to gripper moves | 1.1 s | 1.5 s |

The last row is what a person feels. Nearly all of it is on purpose: the gripper's speed is limited to 16 cm/s (10 cm/s with a cube), so it arrives later than a quick hand.

## Accuracy

![Position error](figures/tracking_error.png)

| Gripper position | Median | RMS | 95 % below | Largest |
|---|---|---|---|---|
| Commanded vs reached in Gazebo | 3.4 mm | 4.6 mm | 8.2 mm | 23 mm |
| Wanted vs commanded | 9.9 mm | 19.3 mm | 42.4 mm | 76 mm |

"Wanted vs commanded" is the speed and acceleration limit catching up after a fast movement.

## Smoothing filters

The recorded hand positions were played through each filter at several strengths. Lower left is better.

![Filters](figures/filters.png)

- One Euro gives the least shake. At 0.6 Hz it has 0.57 mm of shake and 33 ms of lag.
- The Kalman filter is faster (0.80 mm and 5 ms at its best setting) but smooths less. Made stronger, it overshoots.
- **The setting used in these tries (a median of 5 frames, then One Euro) is not the best one:** 0.70 mm and 65 ms. One Euro alone does better on both. It has not been changed, so that these results describe the system that was measured.

## Safety behaviour in the same session

| Check | Result |
|---|---|
| Hand still: gripper command moves | 0.0 mm over the best 10 s |
| Hand gone: arm stops | 162 ms after the last frame arrived; nothing moved afterwards |
| Hand back: joint speed and acceleration | within the limits, all 3 times |
| Control rate | about 48.5 per second |

## Limits of these numbers

- One person who knows the system, one cube, one starting place, 10 tries and 5 without help. They do not say how a newcomer would do.
- The delay starts when a frame can be read. The camera's own delay before that is not included.
- The clocks inside WSL were not reliable on the day. The wall clock jumped by about a second, and the ordinary timer ran up to 5 % slow against the camera. Task times are therefore taken from the camera's timestamps (the live readings were up to 0.7 s shorter with help on, 1.3 s with help off). Delays that compare the two computers use only the 233 of 3010 hand frames where their clocks agreed; over all frames the system delay comes out at 84 ms. Times measured inside WSL alone (the control step, command to joints, the safety checks) may be a few per cent too short. The program now uses WSL's raw clock, which agreed with Windows to the millisecond over 40 s.
- The simulation ran at about 0.97 x real time.
- The help-off comparison is small, and in a fixed order.

## Do it again

```
python tools/analyze_session.py data/trials --summary --figures docs/figures
python tools/compare_filters.py data/trials --figures docs/figures
```
