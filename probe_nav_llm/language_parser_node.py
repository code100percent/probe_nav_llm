"""
language_parser_node.py

Subscribes to free-text scan commands on /scan_command (std_msgs/String),
e.g. "scan the liver", "move slightly left", "go to the right kidney",
and converts them into a target probe pose published on /probe/target_pose
(geometry_msgs/PoseStamped).

This is a deliberately simple, dependency-free rule-based NLU layer so the
whole pipeline runs without any external API key. See
llm_language_parser_node.py for a drop-in replacement that uses an LLM
for more flexible / compositional language understanding (the
"Vision-Language-Action" exploration part of the project).
"""

import os
import re

from probe_nav_llm.ur5 import BASE_FRAME, in_base

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

# Maps loose synonyms in spoken/typed language to canonical region names
# defined in config/regions.yaml.
SYNONYMS = {
    'liver': 'liver',
    'kidney': 'right_kidney',
    'right kidney': 'right_kidney',
    'left kidney': 'left_kidney',
    'heart': 'heart',
    'cardiac': 'heart',
    'bladder': 'bladder',
    'belly': 'abdomen',
    'stomach': 'abdomen',
    'abdomen': 'abdomen',
    'home': 'home',
    'center': 'home',
    'centre': 'home',
    'start': 'home',
}


class LanguageParserNode(Node):
    def __init__(self, node_name='language_parser_node'):
        super().__init__(node_name)
        self.robot_base_targets = self.declare_parameter('robot_base_targets', False).value

        self.declare_parameter('regions_file', '')
        regions_path = self.get_parameter('regions_file').get_parameter_value().string_value
        if not regions_path:
            regions_path = os.path.join(
                get_package_share_directory('probe_nav_llm'), 'config', 'regions.yaml'
            )

        with open(regions_path, 'r') as f:
            data = yaml.safe_load(f)
        self.regions = data['regions']
        self.step = float(data.get('step', 0.02))

        self.sub = self.create_subscription(String, '/scan_command', self.on_command, 10)
        self.pub_target = self.create_publisher(PoseStamped, '/probe/target_pose', 10)
        self.pub_feedback = self.create_publisher(String, '/probe/feedback', 10)

        self.last_region = 'home'
        self.get_logger().info(f'Loaded {len(self.regions)} regions from {regions_path}')

    def on_command(self, msg: String):
        text = msg.data.lower().strip()
        self.get_logger().info(f'Received command: "{text}"')

        region_name, coords = self.match_region(text)
        if coords is None:
            # No explicit region named -> treat as a relative move from
            # the last known target.
            region_name = self.last_region
            coords = self.regions.get(region_name, self.regions['home'])
            modifier_text = text
        else:
            # Strip the matched region phrase before scanning for
            # directional modifiers, so e.g. "right" in "right kidney"
            # isn't double-counted as a "move right" instruction.
            modifier_text = text.replace(region_name.replace('_', ' '), '')
            modifier_text = modifier_text.replace(region_name, '')

        dx, dy, dz = self.parse_modifiers(modifier_text)
        coords = dict(coords)
        coords['x'] += dx
        coords['y'] += dy
        coords['z'] += dz

        self.publish_target(coords)
        self.last_region = region_name

        fb = (f"Navigating probe to '{region_name}' "
              f"at ({coords['x']:.3f}, {coords['y']:.3f}, {coords['z']:.3f}) m")
        self.get_logger().info(fb)
        self.pub_feedback.publish(String(data=fb))

    def match_region(self, text):
        # Exact region key match first (e.g. "right_kidney" or "right kidney")
        for name in self.regions:
            key = name.replace('_', ' ')
            if key in text or name in text:
                return name, self.regions[name]
        # Then loose synonyms
        for syn, region in SYNONYMS.items():
            if syn in text:
                return region, self.regions[region]
        return None, None

    def parse_modifiers(self, text):
        dx, dy, dz = 0.0, 0.0, 0.0
        amount = self.step

        if 'slightly' in text or 'a bit' in text or 'a little' in text:
            amount = self.step * 0.5
        elif 'far' in text or 'a lot' in text or 'much' in text:
            amount = self.step * 2.0

        if re.search(r'\bleft\b', text):
            dy -= amount
        if re.search(r'\bright\b', text):
            dy += amount
        if re.search(r'\bup\b|\bhigher\b|\bsuperior(ly)?\b', text):
            dz += amount
        if re.search(r'\bdown\b|\blower\b|\binferior(ly)?\b', text):
            dz -= amount
        if re.search(r'\bforward\b|\bdeeper\b|\bin\b', text):
            dx += amount
        if re.search(r'\bback(ward)?\b|\bout\b|\bshallower\b', text):
            dx -= amount

        return dx, dy, dz

    def publish_target(self, coords):
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        xyz = [coords[k] for k in 'xyz']
        if self.robot_base_targets:
            pose.header.frame_id = BASE_FRAME
            xyz = in_base(xyz)
            # Region commands specify position; SOFA sets the tool attitude.
        else:
            pose.header.frame_id = 'torso_link'
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = xyz
        pose.pose.orientation.w = 1.0
        self.pub_target.publish(pose)


def main(args=None):
    rclpy.init(args=args)
    node = LanguageParserNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
