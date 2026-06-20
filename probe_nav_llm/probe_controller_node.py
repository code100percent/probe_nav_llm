"""
probe_controller_node.py

Simple kinematic controller for the simulated probe:
- Subscribes to /probe/target_pose (geometry_msgs/PoseStamped)
- Moves the simulated probe toward the target at a fixed max speed
  (linear interpolation per control tick -- swap this out for a real
  arm driver / MoveIt action client when moving beyond simulation)
- Publishes the live probe pose on /probe/current_pose
- Broadcasts a TF transform torso_link -> probe_link for RViz
- Publishes a Marker (sphere) showing the probe's current position
"""

import math

import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.node import Node
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker


class ProbeControllerNode(Node):
    def __init__(self):
        super().__init__('probe_controller_node')

        self.declare_parameter('max_speed', 0.05)     # m/s
        self.declare_parameter('control_rate', 20.0)  # Hz

        self.max_speed = self.get_parameter('max_speed').value
        rate = self.get_parameter('control_rate').value

        self.current = {'x': 0.0, 'y': 0.0, 'z': 0.15}  # start at "home"
        self.target = dict(self.current)
        self.arrived = True

        self.sub_target = self.create_subscription(
            PoseStamped, '/probe/target_pose', self.on_target, 10)
        self.pub_current = self.create_publisher(PoseStamped, '/probe/current_pose', 10)
        self.pub_marker = self.create_publisher(Marker, '/probe/marker', 10)
        self.pub_feedback = self.create_publisher(String, '/probe/feedback', 10)
        self.tf_broadcaster = TransformBroadcaster(self)

        self.dt = 1.0 / rate
        self.timer = self.create_timer(self.dt, self.control_step)
        self.get_logger().info('Probe controller ready.')

    def on_target(self, msg: PoseStamped):
        self.target = {
            'x': msg.pose.position.x,
            'y': msg.pose.position.y,
            'z': msg.pose.position.z,
        }
        self.arrived = False
        self.get_logger().info(f'New target received: {self.target}')

    def control_step(self):
        dx = self.target['x'] - self.current['x']
        dy = self.target['y'] - self.current['y']
        dz = self.target['z'] - self.current['z']
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)

        step = self.max_speed * self.dt
        if dist > step:
            scale = step / dist
            self.current['x'] += dx * scale
            self.current['y'] += dy * scale
            self.current['z'] += dz * scale
        elif not self.arrived:
            self.current = dict(self.target)
            self.arrived = True
            self.pub_feedback.publish(String(data='Probe arrived at target position.'))

        self.publish_pose()
        self.publish_tf()
        self.publish_marker()

    def publish_pose(self):
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = 'torso_link'
        pose.pose.position.x = self.current['x']
        pose.pose.position.y = self.current['y']
        pose.pose.position.z = self.current['z']
        pose.pose.orientation.w = 1.0
        self.pub_current.publish(pose)

    def publish_tf(self):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'torso_link'
        t.child_frame_id = 'probe_link'
        t.transform.translation.x = self.current['x']
        t.transform.translation.y = self.current['y']
        t.transform.translation.z = self.current['z']
        t.transform.rotation.w = 1.0
        self.tf_broadcaster.sendTransform(t)

    def publish_marker(self):
        m = Marker()
        m.header.frame_id = 'torso_link'
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'probe'
        m.id = 0
        m.type = Marker.SPHERE
        m.action = Marker.ADD
        m.pose.position.x = self.current['x']
        m.pose.position.y = self.current['y']
        m.pose.position.z = self.current['z']
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.02
        m.color.r = 0.1
        m.color.g = 0.8
        m.color.b = 0.2
        m.color.a = 1.0
        self.pub_marker.publish(m)


def main(args=None):
    rclpy.init(args=args)
    node = ProbeControllerNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
