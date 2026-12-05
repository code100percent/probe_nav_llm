"""Nominal UR5 URDF chain with a 100 mm flange-mounted ultrasound probe."""
import numpy as np
from scipy.spatial.transform import Rotation

JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
LINKS = ['base', 'shoulder', 'upperarm', 'forearm', 'wrist1', 'wrist2', 'wrist3']
BASE = np.array([[0., 0., 1., .04], [1., 0., 0., .60],
                 [0., 1., 0., .05], [0., 0., 0., 1.]])
# Tool +Z points toward the patient's back. Tool X runs laterally.
ATTITUDE = np.array([[0., 0., -1.], [1., 0., 0.], [0., -1., 0.]])
PROBE_LENGTH = .10


BASE_FRAME = 'ur5_base'


def in_base(points):
    """Transform SOFA scene coordinates to the Z-up robot mounting frame."""
    return (np.asarray(points) - BASE[:3, 3]) @ BASE[:3, :3]


def in_scene(point):
    return BASE[:3, :3] @ point + BASE[:3, 3]


def origin(xyz, rpy):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler('xyz', rpy, degrees=True).as_matrix()
    transform[:3, 3] = xyz
    return transform


ORIGINS = [
    origin((0, 0, .089159), (0, 0, 0)), origin((0, 0, 0), (90, 0, 0)),
    origin((-.425, 0, 0), (0, 0, 0)), origin((-.39225, 0, .10915), (0, 0, 0)),
    origin((0, -.09465, 0), (90, 0, 0)), origin((0, .0823, 0), (90, 180, 180)),
]


def forward(joints):
    links = [BASE]
    for fixed, angle in zip(ORIGINS, joints):
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        links.append(links[-1] @ fixed @ rotation)
    flange = links[-1]
    tip = flange[:3, 3] + PROBE_LENGTH * flange[:3, 2]
    return links, tip


def solve(target, previous, attitude=ATTITUDE):
    joints = np.array(previous, dtype=float)
    for _ in range(60):
        links, tip = forward(joints)
        angular = Rotation.from_matrix(attitude @ links[-1][:3, :3].T).as_rotvec()
        error = np.r_[target-tip, angular]
        if np.linalg.norm(error) < 1e-8:
            return joints, links, tip
        axes = np.array([frame[:3, 2] for frame in links[1:]])
        levers = tip - np.array([frame[:3, 3] for frame in links[1:]])
        jac = np.vstack((np.cross(axes, levers).T, axes.T))
        step = np.linalg.lstsq(jac, error, rcond=1e-5)[0]
        joints += step / max(1, np.max(np.abs(step))/.25)
    raise ValueError('UR5 cannot reach the requested probe pose')


def probe_mesh():
    theta = np.arange(24)*2*np.pi/24
    rings = [(0, .021, .021), (.02, .019, .018), (.075, .015, .009),
             (PROBE_LENGTH-.004, .016, .006), (PROBE_LENGTH, .014, .005)]
    vertices = [[a*np.cos(t), b*np.sin(t), z] for z, a, b in rings for t in theta]
    triangles = []
    for row in range(len(rings)-1):
        for i in range(24):
            a, b = 24*row+i, 24*row+(i+1)%24
            triangles.extend([(a,b,b+24), (a,b+24,a+24)])
    last = 24*(len(rings)-1)
    triangles.extend((last, last+i, last+i+1) for i in range(1,23))
    return np.array(vertices), triangles
