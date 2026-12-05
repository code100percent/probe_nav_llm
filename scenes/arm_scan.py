"""SOFA scene with a UR5, a flange-mounted transducer and full-body skin."""
import json
import os
import socket
import time

import numpy as np
import Sofa.Core
from scipy.spatial.transform import Rotation

from probe_nav_llm.scan_policy import trained_scores
from probe_nav_llm.scan_room import furniture
from probe_nav_llm.depth_camera import camera_mount, camera_pose, ORIGIN, ROTATION
from probe_nav_llm.patient import ASSETS, DEFAULT_BODY, patient
from probe_nav_llm.sofa_scan import CLEAR, Scan
from probe_nav_llm.scan_timing import Timing
from probe_nav_llm.ur5 import ATTITUDE, LINKS, probe_mesh, solve


def rigid_pose(frame):
    return np.r_[frame[:3, 3], Rotation.from_matrix(frame[:3, :3]).as_quat()].tolist()


class ArmScan(Sofa.Core.Controller):
    def __init__(self, root, skin):
        super().__init__(name='ArmScan')
        scores = trained_scores() if os.environ.get('PROBE_NAV_POLICY', 'learned') == 'learned' else None
        self.scan = Scan(skin, scores, Timing.load(os.environ['PROBE_SCAN_CONFIG']))
        roll = float(os.environ.get("PROBE_ROLL_DEG", "0"))
        self.attitude = ATTITUDE @ Rotation.from_euler("z", roll, degrees=True).as_matrix()
        self.channel = socket.fromfd(int(os.environ['PROBE_SCAN_FD']), socket.AF_UNIX,
                                     socket.SOCK_SEQPACKET)
        self.channel.setblocking(False)
        self.last_tick = time.monotonic()
        self.notice = None
        self.request_id = ""
        self.state = "idle"
        self.total = 1
        self.joints, frames, self.tip = solve(self.scan.tip, [0, -1.4, 1.6, -1.6, -1.57, 0], self.attitude)
        self.mount = {}
        for name, vertices, faces, color in camera_mount():
            part = root.addChild(name)
            self.mount[name] = part.addObject('VisualTransform', recursive=True)
            part.addChild('visual').addObject('OglModel', position=vertices, triangles=faces,
                                               color=[*color, 1.])
        self.link_poses = []
        self.addData(name="jointAngles", type="vector<double>", value=self.joints.tolist(),
                     help="UR5 joint positions in radians, shoulder to wrist")
        with np.load(ASSETS / 'ur5.npz') as model:
            for name, frame in zip(LINKS, frames):
                color = '0.32 0.65 0.85 1' if name in ('shoulder','wrist2') else '0.72 0.74 0.76 1'
                self.add_mesh(root, name, model[name], model[name+'_faces'], frame, color)
        vertices, triangles = probe_mesh()
        self.add_mesh(root, 'transducer', vertices, triangles, frames[-1], '0.94 0.94 0.9 1')

    def add_mesh(self, root, name, vertices, triangles, frame, color):
        link = root.addChild(name)
        pose = link.addObject('VisualTransform', name='pose', recursive=True,
                              transform=rigid_pose(frame))
        link.addChild('visual').addObject('OglModel', name='surface', position=vertices,
                                          triangles=triangles, color=color)
        self.link_poses.append(pose)

    def move_camera(self, offsets):
        origin, rotation = camera_pose(offsets)
        for name, pose in self.mount.items():
            frame = np.eye(4)
            frame[:3, 3] = origin - ORIGIN
            if name in ('cameraPost', 'cameraFoot'):
                frame[0, 3] = 0.
            elif name in ('depthCamera', 'depthLens'):
                frame[:3, :3] = rotation @ ROTATION.T
                frame[:3, 3] = origin - frame[:3, :3] @ ORIGIN
            pose.transform.value = rigid_pose(frame)

    def onAnimateBeginEvent(self, event):
        # runSofa can animate faster than wall time. Pace the producer so both
        # the SOFA viewport and ROS consumers see motion at the commanded speed.
        dt = float(event['dt'])
        remaining = self.last_tick + dt - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        self.last_tick = time.monotonic()
        try:
            target = self.channel.recv(512)
        except BlockingIOError:
            target = None
        request = json.loads(target) if target else {}
        if 'camera' in request:
            self.move_camera(request['camera'])
        elif request:
            try:
                self.request_id = request['id']
                if request.get('cancel'):
                    self.scan.steps.clear()
                    self.scan.steps.append(('retract', (CLEAR, *self.tip[1:])))
                    self.state = 'canceling'
                else:
                    self.scan.target(*request['target'])
                    self.state = 'running'
                self.total = len(self.scan.steps)
                self.notice = 'Arm trajectory accepted'
            except ValueError as err:
                self.state = "failed"
                self.notice = str(err)
        if self.scan.steps:
            finished = self.scan.tick(dt)
            try:
                self.joints, frames, self.tip = solve(self.scan.tip, self.joints, self.attitude)
                self.jointAngles.value = self.joints.tolist()
                for pose, frame in zip(self.link_poses, [*frames, frames[-1]]):
                    pose.transform.value = rigid_pose(frame)
                if finished:
                    self.state = 'canceled' if self.state == 'canceling' else 'done'
                    self.notice = ('Scan canceled, probe retracted.' if self.state == 'canceled'
                                   else 'Arm trajectory complete, probe retracted.')
            except ValueError as err:
                self.scan.steps.clear()
                self.scan.tip = tuple(self.tip)
                self.state = "failed"
                self.notice = str(err)
        try:
            self.channel.send(json.dumps([self.joints.tolist(), self.tip.tolist(), self.notice,
                                          self.request_id, self.state, self.scan.phase,
                                          1 - len(self.scan.steps)/max(1, self.total)]).encode())
            self.notice = None
        except BlockingIOError:
            pass


def createScene(root):
    root.dt = 0.025
    root.gravity = [0, 0, 0]
    root.addObject('RequiredPlugin', pluginName=['Sofa.GL.Component.Rendering3D',
                                                'Sofa.Component.AnimationLoop', 'Sofa.Component.Visual'])
    root.addObject('DefaultAnimationLoop')
    root.addObject('DefaultVisualManagerLoop')
    root.addObject('InteractiveCamera', position=[1.65, -1.10, .78],
                   lookAt=[.12, .12, -.02], distance=2.1, zNear=.02, zFar=8.)
    body = os.environ.get('PROBE_NAV_BODY', DEFAULT_BODY)
    skin = patient(body)
    room = root.addChild('furniture')
    for name, vertices, faces, color in furniture(skin):
        room.addChild(name).addObject('OglModel', position=vertices, triangles=faces,
                                      color=[*color, 1.0])
    root.addChild('patient_' + body).addObject('OglModel', name='skin', position=skin.vertices,
                                       triangles=skin.faces, color='0.76 0.50 0.37 1')
    root.addObject(ArmScan(root, skin))
    return root
