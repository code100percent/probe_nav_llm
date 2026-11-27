from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


from probe_nav_llm.patient import BODY_MODELS, DEFAULT_BODY


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('policy', default_value='learned', choices=['learned', 'raster']),
        DeclareLaunchArgument('body', default_value=DEFAULT_BODY, choices=list(BODY_MODELS),
                              description='Patient body displayed on the stretcher.'),
        DeclareLaunchArgument('run_sofa', default_value='runSofa'),
        Node(package='probe_nav_llm', executable='language_parser_node', output='screen'),
        Node(package='probe_nav_llm', executable='sofa_bridge', output='screen',
             parameters=[{'run_sofa': LaunchConfiguration('run_sofa'), 'body': LaunchConfiguration('body'),
                          'policy': LaunchConfiguration('policy')}], on_exit=Shutdown()),
    ])
