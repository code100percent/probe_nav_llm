import os

from launch import LaunchDescription
from launch.actions import RegisterEventHandler
from launch.event_handlers import OnProcessStart
from launch.conditions import IfCondition
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare
from launch.actions import DeclareLaunchArgument, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


from probe_nav_llm.patient import BODY_MODELS, DEFAULT_BODY


def generate_launch_description():
    # Native fullscreen hides the RViz image docks. Maximize the normal window
    # on X11/XWayland; use native fullscreen on Wayland-only displays.
    x11 = bool(os.environ.get('DISPLAY')) and not os.environ.get('QT_QPA_PLATFORM', '').startswith('wayland')
    config = PathJoinSubstitution([FindPackageShare('probe_nav_llm'), 'config', [LaunchConfiguration('rviz_view'), '.rviz']])
    rviz = Node(package='rviz2', executable='rviz2', condition=IfCondition(LaunchConfiguration('rviz')),
                arguments=([] if x11 else ['--fullscreen']) + ['-d', config])
    def maximize(event, context):
        return [Node(package='probe_nav_llm', executable='maximize_rviz', arguments=[str(event.pid)])]

    return LaunchDescription([
        DeclareLaunchArgument('rviz_view', default_value='sofa_scan', choices=['point_cloud', 'sofa_scan']),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('perception', default_value='true' if (x11 or os.environ.get('WAYLAND_DISPLAY')) else 'false'),
        Node(package='probe_nav_llm', executable='perception_node', output='screen',
             condition=IfCondition(LaunchConfiguration('perception'))),
        DeclareLaunchArgument('camera_controls', default_value='true' if (x11 or os.environ.get('WAYLAND_DISPLAY')) else 'false'),
        Node(package='probe_nav_llm', executable='camera_controls',
             condition=IfCondition(LaunchConfiguration('camera_controls'))),
        *([RegisterEventHandler(OnProcessStart(target_action=rviz, on_start=maximize))] if x11 else []),
        rviz,
        DeclareLaunchArgument('policy', default_value='learned', choices=['learned', 'raster']),
        DeclareLaunchArgument('body', default_value=DEFAULT_BODY, choices=list(BODY_MODELS),
                              description='Patient body displayed on the stretcher.'),
        DeclareLaunchArgument('run_sofa', default_value='runSofa'),
        DeclareLaunchArgument('probe_roll_deg', default_value='0.0', description='Probe rotation about the beam axis in degrees'),
        DeclareLaunchArgument('model', default_value='qwen2.5:1.5b'),
        Node(package='probe_nav_llm', executable='ollama_parser', output='screen',
             parameters=[{'robot_base_targets': True, 'model': LaunchConfiguration('model')}]),
        Node(package='probe_nav_llm', executable='sofa_bridge', output='screen',
             parameters=[{'run_sofa': LaunchConfiguration('run_sofa'), 'body': LaunchConfiguration('body'),
                          'policy': LaunchConfiguration('policy'), 'probe_roll_deg': ParameterValue(LaunchConfiguration('probe_roll_deg'), value_type=float)}], on_exit=Shutdown()),
    ])
