"""
llm_language_parser_node.py

Drop-in alternative to language_parser_node.py that uses the Google
Gemini API to interpret free-form, compositional scanning instructions
("can you angle the probe a touch toward the patient's left flank and
press in a little more") into a structured region + offset, which is
then converted to the same /probe/target_pose message.

This node represents the "Vision-Language-Action" exploration described
in the project bullet points: language -> structured action -> robot
motion. It requires the GOOGLE_API_KEY environment variable to be
set, and the `google-generativeai` python package installed
(pip install google-generativeai).

Run this instead of language_parser_node for richer language support:
    ros2 run probe_nav_llm llm_language_parser_node
"""

import json
import os

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from std_msgs.msg import String

try:
    import google.generativeai as genai
except ImportError:
    genai = None


SYSTEM_PROMPT = """You convert natural-language ultrasound probe scanning \
instructions into structured JSON describing the desired probe action.

Valid regions: {regions}

Respond with ONLY a JSON object, no prose, no markdown fences, matching:
{{
  "region": "<one of the valid regions, or null if no region is named>",
  "dx": <float meters, forward(+)/back(-) offset from that region, default 0>,
  "dy": <float meters, patient-right(-)/left(+) offset, default 0>,
  "dz": <float meters, up(+)/down(-) offset, default 0>
}}

Use small offsets (0.01-0.04 m) for words like "slightly", larger (0.04-0.08 m)
for "a lot"/"far". If the instruction is a pure relative move with no region
named (e.g. "move it down a bit"), set region to null and only fill dx/dy/dz.
"""


class LLMLanguageParserNode(Node):
    def __init__(self):
        super().__init__('llm_language_parser_node')

        if genai is None:
            self.get_logger().error(
                "The 'google-generativeai' package is not installed. "
                "Run: pip install google-generativeai"
            )

        self.declare_parameter('regions_file', '')
        self.declare_parameter('model', 'gemini-2.0-flash')
        regions_path = self.get_parameter('regions_file').get_parameter_value().string_value
        if not regions_path:
            regions_path = os.path.join(
                get_package_share_directory('probe_nav_llm'), 'config', 'regions.yaml'
            )
        with open(regions_path, 'r') as f:
            data = yaml.safe_load(f)
        self.regions = data['regions']
        self.model = self.get_parameter('model').get_parameter_value().string_value

        if genai is not None:
            genai.configure(api_key=os.environ.get('GOOGLE_API_KEY', ''))
            self.client = genai.GenerativeModel(self.model)
        else:
            self.client = None
        self.last_region = 'home'

        self.sub = self.create_subscription(String, '/scan_command', self.on_command, 10)
        self.pub_target = self.create_publisher(PoseStamped, '/probe/target_pose', 10)
        self.pub_feedback = self.create_publisher(String, '/probe/feedback', 10)

        self.get_logger().info('LLM language parser ready (model=%s).' % self.model)

    def on_command(self, msg: String):
        text = msg.data.strip()
        self.get_logger().info(f'Received command: "{text}"')

        parsed = self.query_llm(text)
        if parsed is None:
            self.pub_feedback.publish(String(data=f"LLM parse failed for: '{text}'"))
            return

        region = parsed.get('region') or self.last_region
        base = dict(self.regions.get(region, self.regions['home']))
        base['x'] += float(parsed.get('dx', 0.0))
        base['y'] += float(parsed.get('dy', 0.0))
        base['z'] += float(parsed.get('dz', 0.0))

        self.publish_target(base)
        self.last_region = region

        fb = (f"[LLM] Navigating probe to '{region}' at "
              f"({base['x']:.3f}, {base['y']:.3f}, {base['z']:.3f}) m")
        self.get_logger().info(fb)
        self.pub_feedback.publish(String(data=fb))

    def query_llm(self, text):
        if self.client is None:
            return None
        try:
            system_text = SYSTEM_PROMPT.format(regions=list(self.regions.keys()))
            full_prompt = f"{system_text}\n\nUser instruction: {text}"
            response = self.client.generate_content(
                full_prompt,
                generation_config=genai.GenerationConfig(
                    max_output_tokens=200,
                    response_mime_type='application/json',
                ),
            )
            raw = response.text.strip()
            return json.loads(raw)
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f'LLM parsing error: {e}')
            return None

    def publish_target(self, coords):
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = 'torso_link'
        pose.pose.position.x = coords['x']
        pose.pose.position.y = coords['y']
        pose.pose.position.z = coords['z']
        pose.pose.orientation.w = 1.0
        self.pub_target.publish(pose)


def main(args=None):
    rclpy.init(args=args)
    node = LLMLanguageParserNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
