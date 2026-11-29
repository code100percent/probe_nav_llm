import numpy as np
from geometry_msgs.msg import TransformStamped
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from tf2_ros import StaticTransformBroadcaster

from probe_nav_llm.depth_camera import CX, CY, FOCAL, FRAME, HEIGHT, ORIGIN, ROTATION, WIDTH, DepthCamera


from probe_nav_llm.ur5 import BASE, BASE_FRAME, in_base


# Each pixel retains its (row, column) in the organized cloud.
RAY_X = (np.arange(WIDTH, dtype=np.float32) - CX) / FOCAL
RAY_Y = (np.arange(HEIGHT, dtype=np.float32) - CY)[:, None] / FOCAL


def colored_cloud(header, depth, rgb):
    cloud = PointCloud2()
    cloud.header = header
    cloud.height, cloud.width = depth.shape
    cloud.fields = [PointField(name=name, offset=4*i, datatype=PointField.FLOAT32, count=1)
                    for i, name in enumerate(('x', 'y', 'z', 'rgb'))]
    cloud.point_step = 16
    cloud.row_step = cloud.width * cloud.point_step
    cloud.is_dense = False
    points = np.empty((*depth.shape, 4), dtype='<f4')
    points[..., 0] = depth * RAY_X
    points[..., 1] = depth * RAY_Y
    points[..., 2] = depth
    # PCL's rgb field stores packed 0x00RRGGBB bits in a float32 slot.
    channels = rgb.astype(np.uint32)
    points.view('<u4')[..., 3] = (channels[..., 0] << 16) | (channels[..., 1] << 8) | channels[..., 2]
    cloud.data = points.tobytes()
    return cloud


class DepthPublisher:
    def __init__(self, node, skin):
        self.camera = DepthCamera(skin)
        self.images = node.create_publisher(Image, '/depth_camera/image_raw', 1)
        self.color_images = node.create_publisher(Image, '/rgb_camera/image_raw', 1)
        self.cloud = node.create_publisher(PointCloud2, '/depth_camera/points', 1)
        self.info = node.create_publisher(CameraInfo, '/depth_camera/camera_info', 1)
        self.tf = StaticTransformBroadcaster(node)
        t = TransformStamped()
        t.header.frame_id = BASE_FRAME
        t.header.stamp = node.get_clock().now().to_msg()
        t.child_frame_id = FRAME
        p, q = t.transform.translation, t.transform.rotation
        p.x, p.y, p.z = in_base(ORIGIN)
        q.x, q.y, q.z, q.w = Rotation.from_matrix(BASE[:3, :3].T @ ROTATION).as_quat()
        self.tf.sendTransform(t)
        self.last_ns = None

    def publish(self, angles, stamp):
        ns = stamp.sec*10**9 + stamp.nanosec
        if self.last_ns is not None and 0 <= ns-self.last_ns < 200_000_000:
            return
        self.last_ns = ns
        rgb, frame = self.camera.rgbd(angles)
        image = Image()
        image.header.stamp, image.header.frame_id = stamp, FRAME
        image.width, image.height, image.step = WIDTH, HEIGHT, WIDTH*4
        image.encoding = '32FC1'
        image.data = frame.astype('<f4', copy=False).tobytes()
        info = CameraInfo()
        info.header = image.header
        info.width, info.height = WIDTH, HEIGHT
        info.distortion_model = 'plumb_bob'
        info.d = [0.]*5
        info.k = [FOCAL,0.,CX,0.,FOCAL,CY,0.,0.,1.]
        info.r = [1.,0.,0.,0.,1.,0.,0.,0.,1.]
        info.p = [FOCAL,0.,CX,0.,0.,FOCAL,CY,0.,0.,0.,1.,0.]
        color = Image()
        color.header = image.header
        color.width, color.height, color.step = WIDTH, HEIGHT, WIDTH*3
        color.encoding = 'rgb8'
        color.data = rgb.tobytes()
        self.color_images.publish(color)
        self.images.publish(image)
        self.info.publish(info)
        if self.cloud.get_subscription_count():
            self.cloud.publish(colored_cloud(image.header, frame, rgb))
