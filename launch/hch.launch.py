"""HCH-SLAM node (+ RViz). Playback is done by eval_online.py (paced, max speed) or externally."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, Shutdown
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory('hch_slam')
    config = LaunchConfiguration('config')
    sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value=os.path.join(share, 'config', 'kitti.yaml')),
        DeclareLaunchArgument('result_dir', default_value=''),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('extra_params', default_value='',
                              description='unused placeholder; pass overrides with --ros-args from eval_online.py'),
        Node(package='hch_slam', executable='hch_node', name='hch_slam', output='screen',
             parameters=[config, {'result_dir': LaunchConfiguration('result_dir'), 'use_sim_time': sim_time}]),
        Node(package='rviz2', executable='rviz2', name='hch_rviz', output='log',
             arguments=['-d', os.path.join(share, 'rviz', 'hch.rviz')],
             parameters=[{'use_sim_time': sim_time}], condition=IfCondition(LaunchConfiguration('rviz')),
             on_exit=Shutdown()),  # closing RViz ends the run
    ])
