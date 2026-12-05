from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    use_llm_parser_arg = DeclareLaunchArgument(
        'use_llm_parser',
        default_value='true',
        description='If true, use the LLM-backed parser instead of the rule-based one.'
    )
    use_llm_parser = LaunchConfiguration('use_llm_parser')

    rule_based_parser = Node(
        package='probe_nav_llm',
        executable='language_parser_node',
        name='language_parser_node',
        output='screen',
        condition=UnlessCondition(use_llm_parser),
    )

    llm_parser = Node(
        package='probe_nav_llm',
        executable='ollama_parser',
        name='ollama_parser',
        parameters=[{'model': LaunchConfiguration('model')}],
        output='screen',
        condition=IfCondition(use_llm_parser),
    )

    controller = Node(
        package='probe_nav_llm',
        executable='probe_controller_node',
        name='probe_controller_node',
        output='screen',
    )

    visualizer = Node(
        package='probe_nav_llm',
        executable='trajectory_visualizer_node',
        name='trajectory_visualizer_node',
        output='screen',
    )

    world_frame = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='world_to_torso',
        arguments=['0', '0', '0', '0', '0', '0', 'world', 'torso_link'],
    )

    return LaunchDescription([
        use_llm_parser_arg,
        DeclareLaunchArgument('model', default_value='qwen2.5:1.5b'),
        rule_based_parser,
        llm_parser,
        controller,
        visualizer,
        world_frame,
    ])
