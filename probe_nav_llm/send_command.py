"""
send_command.py

Small CLI utility for testing the pipeline without needing a separate
speech-to-text front end. Publishes free-text strings on /scan_command.

Usage:
    ros2 run probe_nav_llm send_command "scan the liver"
    ros2 run probe_nav_llm send_command          # interactive prompt
"""

import sys

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class CommandSender(Node):
    def __init__(self):
        super().__init__('send_command')
        self.pub = self.create_publisher(String, '/scan_command', 10)

    def send(self, text):
        msg = String()
        msg.data = text
        self.pub.publish(msg)
        self.get_logger().info(f'Sent command: "{text}"')


def main(args=None):
    rclpy.init(args=args)
    node = CommandSender()

    if len(sys.argv) > 1:
        text = ' '.join(sys.argv[1:])
        rclpy.spin_once(node, timeout_sec=0.5)  # let discovery settle
        node.send(text)
        rclpy.spin_once(node, timeout_sec=0.5)
    else:
        print("Enter scan commands (e.g. 'scan the liver', 'move slightly left').")
        print("Ctrl+C to exit.")
        try:
            while rclpy.ok():
                text = input('> ')
                if not text.strip():
                    continue
                rclpy.spin_once(node, timeout_sec=0.1)
                node.send(text)
                rclpy.spin_once(node, timeout_sec=0.2)
        except KeyboardInterrupt:
            pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
