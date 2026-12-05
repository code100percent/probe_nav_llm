"""Own the SOFA subprocess and bridge animation samples to ROS topics."""
import json
import os
from pathlib import Path
import socket
import subprocess
import yaml
import numpy as np
from probe_nav_llm.camera_config import camera_defaults
from probe_nav_llm.depth_camera import LIMITS
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.task import Future
from probe_nav_interfaces.action import ScanRegion
from probe_nav_llm.arm_display import ArmDisplay
from probe_nav_llm.depth_publisher import DepthPublisher

import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float32, Float64MultiArray, String

from probe_nav_llm.sofa_scan import Phantom
from probe_nav_llm.scan_timing import ImageHold, Timing
from probe_nav_llm.ultrasound_reference import ReferenceDisplay
from probe_nav_llm.patient import DEFAULT_BODY, patient
from probe_nav_llm.ur5 import forward, BASE, BASE_FRAME, JOINTS, in_base, in_scene
from scipy.spatial.transform import Rotation


class SofaBridge(Node):
    def __init__(self):
        super().__init__('sofa_probe_arm')
        binary = self.declare_parameter('run_sofa', 'runSofa').value
        roll = float(self.declare_parameter('probe_roll_deg', 0.0).value)
        gui = self.declare_parameter('gui', 'imgui').value
        body = self.declare_parameter('body', DEFAULT_BODY).value
        policy = self.declare_parameter('policy', 'learned').value
        if policy not in ('learned', 'raster'):
            raise ValueError(f'Unknown scan policy {policy!r}')
        self.skin = patient(body)
        self.create_subscription(PoseStamped, '/probe/target_pose', self.target, 10)
        self.pose = self.create_publisher(PoseStamped, '/probe/current_pose', 10)
        self.joints = self.create_publisher(JointState, '/joint_states', 10)
        self.force = self.create_publisher(Float32, '/probe/contact_force', 10)
        self.image = self.create_publisher(Image, '/probe/bmode', 10)
        self.segmentation = self.create_publisher(Image, "/probe/organ_labels", 1)
        self.feedback = self.create_publisher(String, '/probe/feedback', 10)
        defaults = camera_defaults()
        self.channel, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.channel.setblocking(False)
        scene = Path(get_package_share_directory('probe_nav_llm')) / 'scenes' / 'arm_scan.py'
        config = os.environ.get('PROBE_SCAN_CONFIG', scene.parent.parent / 'config' / 'scan_config.yaml')
        timing = Timing.load(config)
        self.image_hold = ImageHold(timing.final_image_hold_s)
        with child:
            env = dict(os.environ, PROBE_SCAN_FD=str(child.fileno()), PROBE_NAV_BODY=body,
                       PROBE_SCAN_CONFIG=str(config), PROBE_NAV_POLICY=policy, PROBE_ROLL_DEG=str(roll))
            self.process = subprocess.Popen([binary, '-l', 'SofaPython3', '-g', gui, '-a', str(scene)],
                                            env=env, pass_fds=(child.fileno(),))
        self.display = ArmDisplay(self)
        self.depth = DepthPublisher(self, self.skin)
        self.camera_offsets = [0.] * 6
        self.adjust_camera(Float64MultiArray(data=list(map(float, defaults))))
        self.create_subscription(Float64MultiArray, '/rgbd_camera/offsets', self.adjust_camera, 1)
        with (scene.parent.parent / 'config' / 'regions.yaml').open() as stream:
            self.regions = yaml.safe_load(stream)['regions']
        self.phantom = Phantom(self.skin)
        self.references = ReferenceDisplay(self.regions)
        self.reference_pub = self.create_publisher(Image, "/probe/ultrasound_reference", 1)
        self.last_reference = None
        self.reference_ms = 0
        self.busy = False
        self.active = None
        self.request_id = None
        self.outcome = None
        self.last_progress = None
        self.action = ActionServer(self, ScanRegion, '/probe/scan', self.execute,
                                   goal_callback=self.goal, cancel_callback=self.cancel)
        self.create_timer(0.025, self.poll_scene)

    def adjust_camera(self, msg):
        values = list(msg.data)
        if len(values) != 6 or not np.all(np.abs(values) <= LIMITS):
            self.get_logger().warning('Invalid RGB-D camera offsets')
            return
        if values == self.camera_offsets:
            return
        try:
            self.send_request({'camera': values})
        except BlockingIOError:
            self.get_logger().warning('Camera command queue full')
            return
        self.depth.camera.set_pose(values)
        self.camera_offsets = values

    def goal(self, request):
        if self.busy or request.region == 'home' or request.region not in self.regions:
            return GoalResponse.REJECT
        self.busy = True
        return GoalResponse.ACCEPT

    def send_request(self, request):
        self.channel.send(json.dumps(request).encode())

    async def execute(self, handle):
        self.active = handle
        self.request_id = bytes(handle.goal_id.uuid).hex()
        self.outcome = Future()
        self.last_progress = None
        try:
            coords = self.regions[handle.request.region]
            self.send_request({'id': self.request_id, 'target': [coords[k] for k in 'xyz']})
            state, message = await self.outcome
            if state == 'canceled':
                handle.canceled()
            elif state == 'done':
                handle.succeed()
            else:
                handle.abort()
            return ScanRegion.Result(message=message)
        except OSError as err:
            handle.abort()
            return ScanRegion.Result(message=str(err))
        finally:
            self.busy = False
            self.active = None

    def cancel(self, handle):
        if self.active is None or handle.goal_id != self.active.goal_id or self.outcome.done():
            return CancelResponse.REJECT
        try:
            self.send_request({'id': self.request_id, 'cancel': True})
        except OSError:
            return CancelResponse.REJECT
        return CancelResponse.ACCEPT

    def target(self, msg):
        if self.busy:
            self.feedback.publish(String(data='Scan action active; cancel it before sending a target.'))
            return
        if msg.header.frame_id != BASE_FRAME:
            self.feedback.publish(String(data='Expected ur5_base target'))
            return
        p = msg.pose.position
        try:
            self.send_request({'id': '', 'target': in_scene([p.x, p.y, p.z]).tolist()})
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
            angles, tip, notice, request_id, state, phase, progress = json.loads(sample)
            if self.active and request_id == self.request_id and not self.outcome.done():
                if state in ('failed', 'canceled', 'done'):
                    if state != 'done' or not self.active.is_cancel_requested:
                        self.outcome.set_result((state, notice or state))
                elif (phase, progress) != self.last_progress:
                    self.active.publish_feedback(ScanRegion.Feedback(phase=phase, progress=progress))
                    self.last_progress = (phase, progress)
            self.publish_sample(angles, tip)
            if notice:
                self.feedback.publish(String(data=notice))

    def publish_sample(self, angles, tip):
        pose = PoseStamped()
        pose.header.frame_id = BASE_FRAME
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = in_base(tip)
        q = pose.pose.orientation
        frames, _ = forward(angles)
        attitude = frames[-1][:3, :3]
        q.x, q.y, q.z, q.w = Rotation.from_matrix(BASE[:3, :3].T @ attitude).as_quat()
        self.pose.publish(pose)
        self.display.publish(angles, pose.header.stamp)
        self.depth.publish(angles, pose.header.stamp)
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
        stamp = pose.header.stamp
        now_ns = stamp.sec*10**9 + stamp.nanosec
        clear = self.image_hold.clear_due(force > 0, now_ns)
        if force > 0:
            image, labels = self.phantom.render(tip, attitude)
            self.publish_frame(self.image, pose.header, image)
            self.publish_frame(self.segmentation, pose.header, labels)
        elif clear:
            blank = np.zeros(self.phantom.map_x.shape, np.uint8)
            self.publish_frame(self.image, pose.header, blank)
            self.publish_frame(self.segmentation, pose.header, blank)
        now_ms = now_ns // 1000000
        frame = self.references.update(tip, force > 0, now_ms)
        if frame is not self.last_reference or (frame is not None and now_ms-self.reference_ms >= 500):
            self.reference_ms = now_ms
            self.last_reference = frame
            if frame is None:
                frame = np.zeros((480, 640), np.uint8)
            self.publish_frame(self.reference_pub, pose.header, frame)

    @staticmethod
    def publish_frame(publisher, header, frame):
        image = Image()
        image.header = header
        image.encoding = "mono8"
        image.height, image.width = frame.shape
        image.step = image.width
        image.data = frame.tobytes()
        publisher.publish(image)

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
