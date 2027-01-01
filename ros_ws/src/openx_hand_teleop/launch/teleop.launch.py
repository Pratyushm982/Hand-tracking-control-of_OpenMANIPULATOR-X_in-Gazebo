"""Hand teleoperation for one arm: UDP bridge + teleop loop (one process), logging to data/sessions.

    ros2 launch openx_hand_teleop teleop.launch.py
    ros2 launch openx_hand_teleop teleop.launch.py session_tag:=phase6_live
    ros2 launch openx_hand_teleop teleop.launch.py calibration:=me session_tag:=phase7
    ros2 launch openx_hand_teleop teleop.launch.py arm_id:=a2 namespace:=arm2 udp_port:=5007   # later

Start the simulation first (openx_teleop_gazebo sim.launch.py) and the tracker on Windows.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(get_package_share_directory('openx_hand_teleop'), 'config', 'teleop_ros.yaml')
    args = [
        DeclareLaunchArgument('arm_id', default_value='a1'),
        DeclareLaunchArgument('namespace', default_value='', description="'' = the ROBOTIS topics"),
        DeclareLaunchArgument('udp_port', default_value='5005'),
        DeclareLaunchArgument('session_tag', default_value='session'),
        DeclareLaunchArgument('teleop_config', default_value=''),
        DeclareLaunchArgument('log', default_value='true'),
        DeclareLaunchArgument('trials', default_value='0', description='a set of N timed tries (Phase 8)'),
        DeclareLaunchArgument('practice', default_value='2', description='practice tries before them'),
        DeclareLaunchArgument('help', default_value='true', description='robot help on at the start'),
        DeclareLaunchArgument('calibration', default_value='',
                              description="user name (data/calibration/<name>.json) or a .json path"),
        DeclareLaunchArgument('neutral_on_engage', default_value='false',
                              description='first engagement maps to the workspace centre (test aid)'),
    ]
    teleop = Node(
        package='openx_hand_teleop', executable='teleop_node', name='teleop', output='screen',
        namespace=LaunchConfiguration('namespace'),
        parameters=[params, {
            'arm_id': LaunchConfiguration('arm_id'),
            'udp_port': LaunchConfiguration('udp_port'),
            'session_tag': LaunchConfiguration('session_tag'),
            'teleop_config': LaunchConfiguration('teleop_config'),
            'log': LaunchConfiguration('log'),
            'trials': LaunchConfiguration('trials'),
            'practice': LaunchConfiguration('practice'),
            'help': LaunchConfiguration('help'),
            'calibration': LaunchConfiguration('calibration'),
            'neutral_on_engage': LaunchConfiguration('neutral_on_engage'),
        }],
        emulate_tty=True,
    )
    return LaunchDescription(args + [teleop])
