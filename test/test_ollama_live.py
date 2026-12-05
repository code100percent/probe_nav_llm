"""Opt-in local model test. Remap all topics away from the simulation."""
import os
import time

from geometry_msgs.msg import PoseStamped
import pytest
import rclpy
from std_msgs.msg import String

from probe_nav_llm.ollama_parser import OllamaParser
from probe_nav_llm.ur5 import BASE_FRAME, in_base


@pytest.mark.skipif(os.getenv('TEST_OLLAMA') != '1', reason='requires local Ollama model')
def test_live_commands():
    rclpy.init(args=['--ros-args', '-p', 'robot_base_targets:=true',
                      '-r', '/scan_command:=/ollama_test/input',
                      '-r', '/probe/target_pose:=/ollama_test/output',
                      '-r', '/probe/feedback:=/ollama_test/feedback'])
    node = OllamaParser()
    poses, feedback = [], []
    sender = node.create_publisher(String, '/ollama_test/input', 10)
    node.create_subscription(PoseStamped, '/ollama_test/output', poses.append, 10)
    node.create_subscription(String, '/ollama_test/feedback', feedback.append, 10)

    def wait(condition):
        deadline = time.monotonic() + 50
        while not condition():
            assert time.monotonic() < deadline, feedback
            rclpy.spin_once(node, timeout_sec=.1)

    try:
        wait(lambda: sender.get_subscription_count() and node.pub_target.get_subscription_count()
             and node.pub_feedback.get_subscription_count())
        cases = [('scan the ' + name.replace('_', ' '), coords)
                 for name, coords in node.regions.items() if name != 'home']
        cases += [('return home', node.regions['home']),
                  ('move slightly left', dict(node.regions['home'], y=-.01)),
                  ('please examine the left kidney', node.regions['left_kidney']),
                  ('scan the brain', None)]
        errors = []
        for text, expected in cases:
            feedback.clear()
            poses.clear()
            sender.publish(String(data=text))
            wait(lambda: feedback)
            print(text, feedback[0].data, flush=True)
            if feedback[0].data.startswith('Ollama parse failed'):
                if expected is not None or 'specify one supported' not in feedback[0].data:
                    errors.append(text)
                assert not poses
                continue
            wait(lambda: poses)
            p = poses[0].pose.position
            assert poses[0].header.frame_id == BASE_FRAME
            if expected is None or [p.x, p.y, p.z] != pytest.approx(
                    in_base([expected[k] for k in 'xyz'])):
                errors.append(text)
        assert not errors, errors
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
