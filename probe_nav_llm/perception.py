"""Visible body regions for the two fixed, supine SOFA patient models."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
import yaml
import cv2
from cv_bridge import CvBridge
from message_filters import Subscriber, TimeSynchronizer
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener

from probe_nav_llm.scan_policy import endpoints
from probe_nav_llm.ur5 import BASE, BASE_FRAME

WINDOW = 'RGB-D perception | Simulated patient'
NAMES = ('Head', 'Neck', 'Chest', 'Abdomen', 'Pelvis', 'Left arm', 'Right arm',
         'Left hand', 'Right hand', 'Left leg', 'Right leg', 'Left foot', 'Right foot')
COLORS = np.array([(255, 202, 70), (170, 240, 80), (80, 215, 255), (100, 245, 155),
                   (245, 160, 220), (255, 165, 90), (80, 145, 255), (255, 230, 130),
                   (80, 220, 255), (230, 140, 240), (140, 245, 170), (250, 200, 210),
                   (160, 220, 255)], np.uint8)


def segment(rgb, depth, k, origin, rotation, regions=None):
    # The simulator shades its skin material uniformly across RGB channels.
    r, g, b = rgb.astype(np.float32).transpose(2, 0, 1)
    skin = ((r > 95) & (abs(g - r * .50/.76) < 2) & (abs(b - r * .37/.76) < 2)
            & np.isfinite(depth) & (depth > 0))
    row, col = np.nonzero(skin)
    rays = np.column_stack(((col-k[2])/k[0], (row-k[5])/k[4], np.ones(len(row))))
    _, y, z = (origin + (rays * depth[row, col, None]) @ rotation.T).T
    # Approximate boundaries in torso_link metres, shared by both meshes.
    # Patient-right limbs are on negative scene Y, independent of camera pose.
    side = (y < 0).astype(int)
    arm = (abs(y) > np.where(z < .02, .235, .20)) & (z < .54) & (z > -.27)
    ids = np.select([z >= .62, z >= .56, arm & (z < -.075), arm, z >= .27,
                     z >= .015, z >= -.14, z >= -.75],
                    [0, 1, 7+side, 5+side, 2, 3, 4, 9+side], default=11+side)
    labels = np.full(depth.shape, -1, np.int16)
    labels[row, col] = ids
    if regions is None:
        return labels
    windows = {}
    for name, region in regions.items():
        if name == 'home':
            continue
        points = endpoints(region['y'], region['z'])
        inside = ((y >= points[:, 0].min()) & (y <= points[:, 0].max()) &
                  (z >= points[:, 1].min()) & (z <= points[:, 1].max()))
        if inside.any():
            windows[name] = (row[inside], col[inside])
    return labels, windows


def annotate(rgb, labels, windows=None):
    scale, margin = 5, 145
    view = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    valid = labels >= 0
    view[valid] = .72*view[valid] + .28*COLORS[labels[valid]]
    view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    canvas = cv2.copyMakeBorder(view, 0, 0, margin, margin, cv2.BORDER_CONSTANT,
                                value=(28, 23, 21))
    sides = [[], []]
    for i, name in enumerate(NAMES):
        rows, cols = np.nonzero(labels == i)
        if len(rows) < 12:
            continue
        # Keep the anchor on a visible pixel even when the arm occludes the centre.
        j = np.argmin((rows-rows.mean())**2 + (cols-cols.mean())**2)
        x, y = int(cols[j]*scale+scale//2), int(rows[j]*scale+scale//2)
        sides[int(x >= view.shape[1]//2)].append((y, x+margin, name, COLORS[i].tolist()))
    # Keep lateral scan callouts beside the matching arm in oblique views.
    arm_edges = {entry[2]: edge for edge, entries in enumerate(sides) for entry in entries}
    for name, (rows, cols) in (windows or {}).items():
        color = (255, 255, 255)
        for row, col in zip(rows, cols):
            x, y = int(col*scale)+margin, int(row*scale)
            cv2.rectangle(canvas, (x, y), (x+scale-1, y+scale-1), color, -1)
        x = int(cols.mean()*scale)+scale//2
        y = int(rows.mean()*scale)+scale//2
        label = 'Abd. scan' if name == 'abdomen' else name.replace('_', ' ').title()
        edge = int(x >= view.shape[1]//2)
        if name in ('left_kidney', 'heart'):
            edge = arm_edges.get('Left arm', edge)
        elif name in ('right_kidney', 'liver'):
            edge = arm_edges.get('Right arm', edge)
        sides[edge].append((y, x+margin, label, color))
    for right, entries in enumerate(sides):
        edge = margin + right*view.shape[1]
        last = -15
        for j, (y, x, name, color) in enumerate(sorted(entries)):
            last = min(max(y, last+35), len(view)-20-35*(len(entries)-j-1))
            cv2.line(canvas, (x, y), (edge, last), color, 1, cv2.LINE_AA)
            cv2.circle(canvas, (x, y), 4, color, -1, cv2.LINE_AA)
            cv2.putText(canvas, name, (edge+10 if right else 10, last+6),
                        cv2.FONT_HERSHEY_SIMPLEX, .62, color, 2, cv2.LINE_AA)
    return canvas


class Perception(Node):
    def __init__(self):
        super().__init__('body_perception')
        self.show = self.declare_parameter('show_window', True).value
        config = Path(get_package_share_directory('probe_nav_llm')) / 'config' / 'regions.yaml'
        self.regions = yaml.safe_load(config.read_text())['regions']
        self.bridge = CvBridge()
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.output = self.create_publisher(Image, '/perception/annotated', 1)
        self.pending = None
        self.sync = TimeSynchronizer([
            Subscriber(self, Image, '/rgb_camera/image_raw'),
            Subscriber(self, Image, '/depth_camera/image_raw'),
            Subscriber(self, CameraInfo, '/depth_camera/camera_info')], 5)
        self.sync.registerCallback(self.receive)
        self.create_timer(.03, self.update)

    def receive(self, rgb, depth, info):
        self.pending = rgb, depth, info

    def update(self):
        if self.show and cv2.waitKey(1) in (27, ord('q')):
            cv2.destroyAllWindows()
            self.show = False
        if self.pending is None:
            return
        rgb, depth, info = self.pending
        # TF can arrive just after the images. Retry until the next frame.
        try:
            tf = self.buffer.lookup_transform(BASE_FRAME, info.header.frame_id,
                                              Time.from_msg(info.header.stamp)).transform
        except TransformException:
            return
        self.pending = None
        p, q = tf.translation, tf.rotation
        origin = BASE[:3, 3] + BASE[:3, :3] @ [p.x, p.y, p.z]
        rotation = BASE[:3, :3] @ Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        color = self.bridge.imgmsg_to_cv2(rgb, 'rgb8')
        ranges = self.bridge.imgmsg_to_cv2(depth, '32FC1')
        labels, windows = segment(color, ranges, info.k, origin, rotation, self.regions)
        frame = annotate(color, labels, windows)
        msg = self.bridge.cv2_to_imgmsg(frame, 'bgr8')
        msg.header = rgb.header
        self.output.publish(msg)
        if self.show:
            cv2.imshow(WINDOW, frame)


def main(args=None):
    rclpy.init(args=args)
    node = Perception()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.show:
            cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()
