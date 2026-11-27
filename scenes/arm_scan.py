"""SOFA scene with a UR5, a flange-mounted transducer and full-body skin."""
import json
import os
import socket

import numpy as np
import Sofa.Core

from probe_nav_llm.scan_policy import trained_scores
from probe_nav_llm.scan_room import furniture
from probe_nav_llm.patient import ASSETS, DEFAULT_BODY, patient
from probe_nav_llm.sofa_scan import Scan
from probe_nav_llm.ur5 import LINKS, PROBE_LENGTH, solve


def transformed(vertices, frame):
    return vertices @ frame[:3, :3].T + frame[:3, 3]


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


class ArmScan(Sofa.Core.Controller):
    def __init__(self, root, skin):
        super().__init__(name='ArmScan')
        scores = trained_scores() if os.environ.get('PROBE_NAV_POLICY', 'learned') == 'learned' else None
        self.scan = Scan(skin, scores)
        self.channel = socket.fromfd(int(os.environ['PROBE_SCAN_FD']), socket.AF_UNIX,
                                     socket.SOCK_SEQPACKET)
        self.channel.setblocking(False)
        self.notice = None
        self.joints, frames, self.tip = solve(self.scan.tip, [0, -1.4, 1.6, -1.6, -1.57, 0])
        self.visuals = []
        with np.load(ASSETS / 'ur5.npz') as model:
            for name, frame in zip(LINKS, frames):
                color = '0.32 0.65 0.85 1' if name in ('shoulder','wrist2') else '0.72 0.74 0.76 1'
                self.add_mesh(root, name, model[name], model[name+'_faces'], frame, color)
        vertices, triangles = probe_mesh()
        self.add_mesh(root, 'transducer', vertices, triangles, frames[-1], '0.94 0.94 0.9 1')

    def add_mesh(self, root, name, vertices, triangles, frame, color):
        mesh = root.addChild(name).addObject('OglModel', position=transformed(vertices, frame),
                                             triangles=triangles, color=color)
        self.visuals.append((mesh, vertices))

    def onAnimateBeginEvent(self, event):
        try:
            target = self.channel.recv(512)
        except BlockingIOError:
            target = None
        if target:
            try:
                self.scan.target(*json.loads(target))
                self.notice = 'Arm trajectory accepted'
            except ValueError as err:
                self.notice = str(err)
        if self.scan.steps:
            finished = self.scan.tick(event['dt'])
            try:
                self.joints, frames, self.tip = solve(self.scan.tip, self.joints)
                for (mesh, local), frame in zip(self.visuals, [*frames, frames[-1]]):
                    mesh.position.value = transformed(local, frame)
                if finished:
                    self.notice = 'Arm trajectory complete, probe retracted.'
            except ValueError as err:
                self.scan.steps.clear()
                self.scan.tip = tuple(self.tip)
                self.notice = str(err)
        try:
            self.channel.send(json.dumps([self.joints.tolist(), self.tip.tolist(), self.notice]).encode())
            self.notice = None
        except BlockingIOError:
            pass


def createScene(root):
    root.dt = 0.025
    root.gravity = [0, 0, 0]
    root.addObject('RequiredPlugin', pluginName=['Sofa.GL.Component.Rendering3D',
                                                'Sofa.Component.AnimationLoop', 'Sofa.Component.Visual'])
    root.addObject('DefaultAnimationLoop')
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
