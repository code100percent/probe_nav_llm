"""
trajectory_visualizer_node.py

Subscribes to /probe/current_pose and produces two visualizations:
1. An RViz LINE_STRIP Marker on /probe/trajectory_marker showing the
   accumulated 3D path of the probe over the phantom.
2. A 2D top-down OpenCV rendering (phantom outline + scan path +
   current probe position) published as a sensor_msgs/Image on
   /probe/view, viewable in RViz (Image display) or with rqt_image_view.
"""

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import Image
from visualization_msgs.msg import Marker


class TrajectoryVisualizerNode(Node):
    def __init__(self):
        super().__init__('trajectory_visualizer_node')

        self.declare_parameter('max_path_points', 500)
        self.declare_parameter('canvas_size', 500)
        self.declare_parameter('scale_px_per_m', 1000.0)

        self.max_points = self.get_parameter('max_path_points').value
        self.canvas_size = self.get_parameter('canvas_size').value
        self.scale = self.get_parameter('scale_px_per_m').value

        self.path = []
        self.bridge = CvBridge()

        self.sub = self.create_subscription(
            PoseStamped, '/probe/current_pose', self.on_pose, 10)
        self.pub_marker = self.create_publisher(Marker, '/probe/trajectory_marker', 10)
        self.pub_image = self.create_publisher(Image, '/probe/view', 10)
        self.get_logger().info('Trajectory visualizer ready.')

    def on_pose(self, msg: PoseStamped):
        p = (msg.pose.position.x, msg.pose.position.y, msg.pose.position.z)
        self.path.append(p)
        if len(self.path) > self.max_points:
            self.path.pop(0)

        self.publish_line_marker(msg.header.frame_id)
        self.publish_cv_view()

    def publish_line_marker(self, frame_id):
        m = Marker()
        m.header.frame_id = frame_id
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'trajectory'
        m.id = 1
        m.type = Marker.LINE_STRIP
        m.action = Marker.ADD
        m.scale.x = 0.004
        m.color.r = 1.0
        m.color.g = 0.6
        m.color.b = 0.0
        m.color.a = 1.0
        for (x, y, z) in self.path:
            m.points.append(Point(x=x, y=y, z=z))
        self.pub_marker.publish(m)

    def publish_cv_view(self):
        size = self.canvas_size
        canvas = np.full((size, size, 3), 30, dtype=np.uint8)

        # Stylized torso outline (ellipse) as a stand-in phantom
        axes = (int(0.11 * self.scale), int(0.16 * self.scale))
        center = (size // 2, size // 2)
        cv2.ellipse(canvas, center, axes, 0, 0, 360, (60, 60, 60), -1)
        cv2.ellipse(canvas, center, axes, 0, 0, 360, (120, 120, 120), 2)

        def to_px(x, y):
            cx = size // 2 + int(y * self.scale)
            cy = size // 2 - int(x * self.scale)
            return cx, cy

        for i in range(1, len(self.path)):
            p1 = to_px(self.path[i - 1][0], self.path[i - 1][1])
            p2 = to_px(self.path[i][0], self.path[i][1])
            cv2.line(canvas, p1, p2, (0, 165, 255), 2)

        if self.path:
            cx, cy = to_px(self.path[-1][0], self.path[-1][1])
            cv2.circle(canvas, (cx, cy), 6, (0, 255, 0), -1)

        cv2.putText(canvas, 'Probe Trajectory (top-down)', (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)

        img_msg = self.bridge.cv2_to_imgmsg(canvas, encoding='bgr8')
        img_msg.header.stamp = self.get_clock().now().to_msg()
        img_msg.header.frame_id = 'torso_link'
        self.pub_image.publish(img_msg)


def main(args=None):
    rclpy.init(args=args)
    node = TrajectoryVisualizerNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
