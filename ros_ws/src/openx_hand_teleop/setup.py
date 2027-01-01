from glob import glob

from setuptools import setup

package_name = 'openx_hand_teleop'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    description='Thin ROS 2 nodes for hand teleoperation of the OpenMANIPULATOR-X.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'arm_commander = openx_hand_teleop.arm_commander:main',
            'scripted_pick = openx_hand_teleop.scripted_pick:main',
            'udp_bridge_node = openx_hand_teleop.udp_bridge_node:main',
            'teleop_node = openx_hand_teleop.teleop_node:main',
        ],
    },
)
