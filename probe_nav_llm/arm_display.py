"""Publish SOFA's UR5 kinematic chain and link meshes for RViz."""
import numpy as np
from geometry_msgs.msg import TransformStamped
from scipy.spatial.transform import Rotation
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from probe_nav_llm.scan_room import robot_table
from probe_nav_llm.ur5 import BASE_FRAME, in_base, LINKS, PROBE_LENGTH, forward


def table_markers():
    markers = []
    for i, (_, vertices, _, color) in enumerate(robot_table()):
        marker = Marker()
        vertices = in_base(vertices)
        marker.header.frame_id = BASE_FRAME
        marker.ns, marker.id = 'robot_table', i
        marker.type = Marker.CUBE
        marker.pose.orientation.w = 1.
        center = marker.pose.position
        center.x, center.y, center.z = vertices.mean(axis=0)
        marker.scale.x, marker.scale.y, marker.scale.z = np.ptp(vertices, axis=0)
        marker.color.r, marker.color.g, marker.color.b = color
        marker.color.a = 1.
        markers.append(marker)
    return markers


class ArmDisplay:
    def __init__(self, node):
        self.tf = TransformBroadcaster(node)
        self.markers = node.create_publisher(MarkerArray, '/probe/arm_markers', 1)
        self.table = table_markers()
        self.last_refresh = -2.0

    def publish(self, angles, stamp):
        links, tip = forward(angles)
        probe = links[-1].copy()
        probe[:3, 3] = tip
        parent = BASE_FRAME
        previous = links[0]
        transforms = []
        markers = []
        seconds = stamp.sec + stamp.nanosec * 1e-9
        refresh = seconds - self.last_refresh >= 1 or seconds < self.last_refresh
        for i, (name, frame) in enumerate(zip([*LINKS, 'probe'], [*links, probe])):
            child = f'ur5_{name}' if name != 'probe' else 'probe_link'
            if i > 0:
                relative = np.linalg.solve(previous, frame)
                t = TransformStamped()
                t.header.frame_id, t.header.stamp, t.child_frame_id = parent, stamp, child
                v, q = t.transform.translation, t.transform.rotation
                v.x, v.y, v.z = relative[:3, 3]
                q.x, q.y, q.z, q.w = Rotation.from_matrix(relative[:3,:3]).as_quat()
                transforms.append(t)
                parent, previous = child, frame
            if refresh:
                m = Marker()
                m.header.frame_id = child
                m.frame_locked = True
                m.ns, m.id = 'ur5', i
                m.pose.orientation.w = 1.
                m.color.r, m.color.g, m.color.b, m.color.a = .4,.65,.8,1.
                if name == 'probe':
                    m.type = Marker.CYLINDER
                    m.scale.x, m.scale.y, m.scale.z = .032,.025,PROBE_LENGTH
                    m.pose.position.z = -PROBE_LENGTH/2
                else:
                    m.type = Marker.MESH_RESOURCE
                    m.mesh_resource = f'package://probe_nav_llm/meshes/{name}.stl'
                    m.scale.x = m.scale.y = m.scale.z = 1.
                markers.append(m)
        self.tf.sendTransform(transforms)
        if refresh:
            self.markers.publish(MarkerArray(markers=markers + self.table))
            self.last_refresh = seconds
