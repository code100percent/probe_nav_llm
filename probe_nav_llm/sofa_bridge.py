"""Own the SOFA subprocess and bridge animation samples to ROS topics."""
import json
import os
from pathlib import Path
import socket
import subprocess

import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float32, String

from probe_nav_llm.sofa_scan import Phantom
from probe_nav_llm.patient import DEFAULT_BODY, patient
from probe_nav_llm.ur5 import ATTITUDE, JOINTS
from scipy.spatial.transform import Rotation


class SofaBridge(Node):
    def __init__(self):
        super().__init__('sofa_probe_arm')
        binary = self.declare_parameter('run_sofa', 'runSofa').value
        gui = self.declare_parameter('gui', 'imgui').value
        body = self.declare_parameter('body', DEFAULT_BODY).value
        policy = self.declare_parameter('policy', 'learned').value
        if policy not in ('learned', 'raster'):
            raise ValueError(f'Unknown scan policy {policy!r}')
        self.skin = patient(body)
        self.phantom = Phantom(self.skin)
        self.create_subscription(PoseStamped, '/probe/target_pose', self.target, 10)
        self.pose = self.create_publisher(PoseStamped, '/probe/current_pose', 10)
        self.joints = self.create_publisher(JointState, '/joint_states', 10)
        self.force = self.create_publisher(Float32, '/probe/contact_force', 10)
        self.image = self.create_publisher(Image, '/probe/bmode', 10)
        self.feedback = self.create_publisher(String, '/probe/feedback', 10)
        self.channel, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.channel.setblocking(False)
        scene = Path(get_package_share_directory('probe_nav_llm')) / 'scenes' / 'arm_scan.py'
        with child:
            env = dict(os.environ, PROBE_SCAN_FD=str(child.fileno()), PROBE_NAV_BODY=body,
                       PROBE_NAV_POLICY=policy)
            self.process = subprocess.Popen([binary, '-l', 'SofaPython3', '-g', gui, '-a', str(scene)],
                                            env=env, pass_fds=(child.fileno(),))
        self.create_timer(0.025, self.poll_scene)

    def target(self, msg):
        if msg.header.frame_id != 'torso_link':
            self.feedback.publish(String(data='Expected torso_link target'))
            return
        p = msg.pose.position
        try:
            self.channel.send(json.dumps([p.x, p.y, p.z]).encode())
        except BlockingIOError:
            self.feedback.publish(String(data='SOFA command queue full'))

    def poll_scene(self):
        if self.process.poll() is not None:
            self.get_logger().info(f'SOFA exited with status {self.process.returncode}')
            rclpy.try_shutdown()
            return
        # Bound each callback so incoming commands also get executor time.
        for _ in range(16):
            try:
                sample = self.channel.recv(1024)
            except BlockingIOError:
                break
            if not sample:
                break
            angles, tip, notice = json.loads(sample)
            self.publish_sample(angles, tip)
            if notice:
                self.feedback.publish(String(data=notice))

    def publish_sample(self, angles, tip):
        pose = PoseStamped()
        pose.header.frame_id = 'torso_link'
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = tip
        q = pose.pose.orientation
        q.x, q.y, q.z, q.w = Rotation.from_matrix(ATTITUDE).as_quat()
        self.pose.publish(pose)
        joints = JointState()
        joints.header = pose.header
        joints.name = JOINTS
        joints.position = angles
        self.joints.publish(joints)
        try:
            force = max(0.0, self.skin.height(*tip[1:]) - tip[0]) * 1000
        except ValueError:
            force = 0.0  # Above empty space during a retracted transfer.
        self.force.publish(Float32(data=force))
        if force > 0:
            frame = self.phantom.image(tip)
            image = Image()
            image.header = pose.header
            image.encoding = 'mono8'
            image.height, image.width = frame.shape
            image.step = image.width
            image.data = frame.tobytes()
            self.image.publish(image)

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.channel.close()


def main(args=None):
    rclpy.init(args=args)
    node = SofaBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()
