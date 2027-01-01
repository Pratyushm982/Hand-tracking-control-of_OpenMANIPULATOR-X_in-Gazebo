# Copyright 2024 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified from open_manipulator_bringup/launch/open_manipulator_x_gazebo.launch.py
# (ROBOTIS-GIT/open_manipulator, branch jazzy, commit 17efe42) for this project:
# - headless by default: Gazebo server only (`gz sim -s`), the GUI only with headless:=false
#   (decision D21: keep the laptop light, same pattern as the TurtleBot project);
# - one spawner for all three controllers (parallel spawners timed out on list_controllers);
# - `world` argument kept; default is our pick_place world (Phase 4);
# - position_proportional_gain 0.8 for gz_ros2_control (default 0.1 = 0.1 s first-order lag; D28);
# - flat box finger pads for contact and 20 g fingers (D45), see finger_pads();
# - bridges each cube's pose (/model/<cube>/pose, tf2_msgs/TFMessage) for success checks.
"""Light OpenMANIPULATOR-X simulation in Gazebo Harmonic.

    ros2 launch openx_teleop_gazebo sim.launch.py                    # headless, pick_place world
    ros2 launch openx_teleop_gazebo sim.launch.py headless:=false    # with the Gazebo window
    ros2 launch openx_teleop_gazebo sim.launch.py world:=empty_world # ROBOTIS empty world
"""

import os
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            RegisterEventHandler, SetEnvironmentVariable)
from launch.conditions import UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import xacro


def finger_pads(urdf: str) -> str:
    """Contact geometry of the two fingers: a flat box over the gripping part of each finger instead
    of its 2700-triangle mesh, and 20 g instead of 1 g per finger. With the originals a held cube
    slipped out in most lifts. Shape and looks (visual mesh) are unchanged: the box spans the last
    41 mm of the finger and its inner face is the mesh's inner face (local y = 0)."""
    root = ET.fromstring(urdf)
    for side, sign in (('left', 1), ('right', -1)):
        link = next(e for e in root.findall('link') if e.get('name').endswith(f'gripper_{side}_link'))
        col = link.find('collision')
        col.find('origin').set('xyz', f'0.0445 {sign * 0.004} 0')
        geo = col.find('geometry')
        geo.clear()
        ET.SubElement(geo, 'box', size='0.041 0.008 0.024')
        link.find('inertial/mass').set('value', '0.02')
        for k in ('ixx', 'iyy', 'izz'):
            link.find('inertial/inertia').set(k, '5.0e-06')
    return ET.tostring(root, encoding='unicode')


# Gazebo window camera (x y z roll pitch yaw): behind and above the robot, so left, right and far are
# the same on screen as for the hand over the table picture (D46).
VIEW = '-0.28 -0.16 0.46 0 0.75 0.36'


def gui_config() -> str:
    """Gazebo's own default window layout with our camera (the world file's <gui><camera> is ignored)."""
    default = Path('/opt/ros/jazzy/opt/gz_sim_vendor/share/gz/gz-sim8/gui/gui.config').read_text()
    out = Path(tempfile.gettempdir()) / 'openx_gui.config'
    out.write_text(re.sub(r'<camera_pose>.*?</camera_pose>', f'<camera_pose>{VIEW}</camera_pose>', default))
    return str(out)


def generate_launch_description():
    description_path = get_package_share_directory('open_manipulator_description')
    bringup_path = get_package_share_directory('open_manipulator_bringup')
    own_path = get_package_share_directory('openx_teleop_gazebo')

    resource_path = SetEnvironmentVariable(
        name='GZ_SIM_RESOURCE_PATH',
        value=':'.join([
            os.path.join(own_path, 'worlds'),
            os.path.join(own_path, 'models'),
            os.path.join(bringup_path, 'worlds'),
            str(Path(description_path).parent.resolve()),
        ]),
    )

    world = LaunchConfiguration('world')
    headless = LaunchConfiguration('headless')

    # Server only (-s); -r starts the physics immediately; -v 1 keeps the log quiet.
    gazebo_server = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')),
        launch_arguments=[('gz_args', ['-s -r -v 1 ', world, '.sdf'])],
    )
    gazebo_gui = ExecuteProcess(cmd=['gz', 'sim', '-g', '-v', '1', '--gui-config', gui_config()], output='screen',
                                condition=UnlessCondition(headless))

    xacro_file = os.path.join(description_path, 'urdf', 'open_manipulator_x',
                              'open_manipulator_x.urdf.xacro')
    robot_desc = xacro.process_file(xacro_file, mappings={'use_sim': 'true'}).toprettyxml(indent='  ')
    robot_desc = finger_pads(robot_desc)
    # gz_ros2_control drives position joints with v = gain * error * update_rate, i.e. a first-order
    # lag T = 1 / (gain * 100 Hz). The default gain 0.1 gives T = 0.1 s (measured: 160 ms behind,
    # 87 % amplitude at 0.5 Hz); 0.8 gives ~12 ms and stays under the documented limit of 1.
    gain = LaunchConfiguration('position_gain')
    robot_desc_parts = robot_desc.split('</parameters>', 1)
    if len(robot_desc_parts) != 2:
        raise RuntimeError('gz_ros2_control <parameters> not found in the ROBOTIS description')

    desc = [robot_desc_parts[0], '</parameters>\n      <position_proportional_gain>', gain,
            '</position_proportional_gain>', robot_desc_parts[1]]

    robot_state_publisher = Node(
        package='robot_state_publisher', executable='robot_state_publisher', output='screen',
        parameters=[{'robot_description': ParameterValue(desc, value_type=str), 'use_sim_time': True}],
    )
    spawn = Node(
        package='ros_gz_sim', executable='create', output='screen',
        arguments=['-string', desc, '-name', 'open_manipulator_x', '-allow_renaming', 'true',
                   '-x', '0.0', '-y', '0.0', '-z', '0.0'],
    )
    # One spawner loads the three controllers one after another. Two spawners started in
    # parallel (as in the ROBOTIS launch) timed out on /controller_manager/list_controllers here.
    controllers = Node(package='controller_manager', executable='spawner', output='screen',
                       arguments=['joint_state_broadcaster', 'arm_controller', 'gripper_controller',
                                  '--controller-manager', '/controller_manager',
                                  '--controller-manager-timeout', '60'])
    # /clock, plus each cube's world pose. The cubes publish it themselves (PosePublisher in
    # pick_place.sdf); Gazebo's world-wide dynamic_pose stream loses the entity names in the bridge.
    cubes = ['red_cube', 'green_cube', 'blue_cube']
    bridge = Node(package='ros_gz_bridge', executable='parameter_bridge', output='screen',
                  arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'] +
                            [f'/model/{c}/pose@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V' for c in cubes])

    return LaunchDescription([
        DeclareLaunchArgument('world', default_value='pick_place',
                              description='World file name in GZ_SIM_RESOURCE_PATH, without .sdf'),
        DeclareLaunchArgument('position_gain', default_value='0.8',
                              description='gz_ros2_control position_proportional_gain (ROBOTIS default 0.1)'),
        DeclareLaunchArgument('headless', default_value='true',
                              description='true: Gazebo server only, no window (lighter)'),
        resource_path,
        gazebo_server,
        gazebo_gui,
        bridge,
        robot_state_publisher,
        spawn,
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[controllers])),
    ])
