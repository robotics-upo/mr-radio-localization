"""Headless copy of uwb_localization/launch/localization_dataset.launch.py.

Same nodes, parameters and remappings. Differences: the bag path and rate are
arguments (upstream hard-codes an .mcap name that is not the one published),
the outputs are recorded, and everything stops when the bag ends.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess,
                            RegisterEventHandler, TimerAction)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

RECORDED = [
    '/eliko_optimization_node/optimized_T',
    '/eliko_optimization_node/ransac_optimized_T',
    '/pose_graph_node/agv_anchor',
    '/pose_graph_node/uav_anchor',
    '/agv/odom',
    '/uav/odom',
    '/agv/Ego_Vel_Twist',
    '/uav/Ego_Vel_Twist',
    '/dll_node/pose_estimation',
    '/dll_node_arco/pose_estimation',
]


def radar_node(robot, config):
    topics = ['filtered_pointcloud', 'Ego_Vel_Twist', 'inlier_pointcloud',
              'outlier_pointcloud', 'raw_pointcloud']
    return Node(
        package='radar_odom', executable='radar_pcl_processor', output='screen',
        name=f'{robot}_radar_pcl_processor',
        remappings=[(f'/{topic}', f'{robot}/{topic}') for topic in topics],
        parameters=[config])


def generate_launch_description():
    config = os.path.join(get_package_share_directory('uwb_localization'),
                          'config', 'params_dataset.yaml')
    radar_dir = os.path.join(get_package_share_directory('radar_odom'), 'config')

    nodes = [
        Node(package='uwb_localization', executable=executable, name=name,
             output='screen', parameters=[config])
        for executable, name in [
            ('uav_odometry_node', 'uav_odometry_node'),
            ('agv_odometry_node', 'agv_odometry_node'),
            ('global_opt_node_eliko', 'eliko_global_opt_node'),
            ('pose_optimization_node', 'pose_optimization_node')]]
    nodes += [radar_node('uav', os.path.join(radar_dir, 'config_uav.yaml')),
              radar_node('agv', os.path.join(radar_dir, 'config_agv.yaml'))]

    record = ExecuteProcess(
        cmd=['ros2', 'bag', 'record', '--use-sim-time', '-o',
             LaunchConfiguration('record_dir'), '--topics', *RECORDED],
        output='screen')
    play = ExecuteProcess(
        cmd=['ros2', 'bag', 'play', LaunchConfiguration('bag'), '--clock',
             '--rate', LaunchConfiguration('rate')],
        output='screen')
    stop = RegisterEventHandler(OnProcessExit(
        target_action=play,
        on_exit=[TimerAction(period=3.0, actions=[EmitEvent(event=Shutdown())])]))

    return LaunchDescription([
        DeclareLaunchArgument('bag'),
        DeclareLaunchArgument('record_dir'),
        DeclareLaunchArgument('rate', default_value='1.0'),
        # The pose graphs are written on SIGINT: leave time for a running solve.
        DeclareLaunchArgument('sigterm_timeout', default_value='30'),
        *nodes, record, stop,
        TimerAction(period=5.0, actions=[play]),
    ])
