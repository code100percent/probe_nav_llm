"""Pinhole depth camera looking down from patient-right (+Y in torso_link)."""
import numpy as np
from scipy.spatial.transform import Rotation

from probe_nav_llm.patient import ASSETS
from probe_nav_llm.scan_room import box, furniture, FLOOR
from probe_nav_llm.ur5 import LINKS, forward, probe_mesh

ORIGIN = np.array([1.02, .52, .40])
TARGET = np.array([.16, 0., .05])
Z = TARGET - ORIGIN
Z /= np.linalg.norm(Z)
X = np.cross(Z, [0, 0, 1])
X /= np.linalg.norm(X)
ROTATION = np.column_stack((X, np.cross(Z, X), Z))
FRAME = 'depth_camera_optical_frame'
WIDTH, HEIGHT = 160, 120
FOCAL = 126.
CX, CY = (WIDTH-1)/2, (HEIGHT-1)/2


# Offsets in centimetres (patient right, toward head, up) and degrees.
LIMITS = (35, 45, 35, 180, 80, 100)


def camera_pose(offsets):
    right, head, up, roll, pitch, yaw = offsets
    origin = ORIGIN + np.array([up, right, head]) / 100
    # Optical Z is forward, X right and Y down.
    rotation = ROTATION @ Rotation.from_euler('YXZ', [yaw, pitch, roll], degrees=True).as_matrix()
    return origin, rotation


def camera_mount():
    yield 'cameraFoot', *box((FLOOR+.018,.65,.40), (.036,.23,.22)), (.25,.27,.30)
    yield 'cameraPost', *box(((FLOOR+1.37)/2,.65,.40), (1.37-FLOOR,.023,.023)), (.45,.47,.50)
    yield 'cameraBracket', *box((1.02,.585,.40), (.023,.13,.023)), (.45,.47,.50)
    for name, center, size, color in [
        ('depthCamera', (0,0,-.022), (.105,.042,.044), (.16,.18,.20)),
        ('depthLens', (0,0,-.001), (.019,.019,.006), (.15,.42,.60)),
    ]:
        vertices, faces = box(center, size)
        yield name, vertices @ ROTATION.T + ORIGIN, faces, color


def raster(buffer, vertices, faces, rgb, colors, origin, rotation):
    """Z-buffer opaque triangles in pixel tiles with perspective-correct depth."""
    cam = (np.asarray(vertices) - origin) @ rotation
    tri = cam[np.asarray(faces)]
    keep = np.all(tri[:,:,2] > .02, axis=1)
    colors = np.broadcast_to(colors, (len(tri), 3))[keep]
    tri = tri[keep]
    if not len(tri):
        return
    normals = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    shade = .55 + .45 * np.abs(normals @ np.array([.36,-.48,-.8]))
    colors = (255 * colors * shade[:,None]).astype(np.uint8)
    uv = tri[:,:,:2] * (FOCAL/tri[:,:,2,None]) + (CX,CY)
    lo, hi = uv.min(axis=1), uv.max(axis=1)
    a = uv[:,0]
    b, c = uv[:,1]-a, uv[:,2]-a
    det = b[:,0]*c[:,1] - b[:,1]*c[:,0]
    inv_z = 1/tri[:,:,2]
    for y in range(0, HEIGHT, 8):
        row = (lo[:,1] <= y+7) & (hi[:,1] >= y) & (abs(det) > 1e-8)
        for x in range(0, WIDTH, 8):
            idx = np.flatnonzero(row & (lo[:,0] <= x+7) & (hi[:,0] >= x))
            if not len(idx):
                continue
            dx = np.arange(x,x+8)[None,None,:] - a[idx,0,None,None]
            dy = np.arange(y,y+8)[None,:,None] - a[idx,1,None,None]
            u = (dx*c[idx,1,None,None]-dy*c[idx,0,None,None])/det[idx,None,None]
            v = (dy*b[idx,0,None,None]-dx*b[idx,1,None,None])/det[idx,None,None]
            w = 1-u-v
            inv = w*inv_z[idx,0,None,None]+u*inv_z[idx,1,None,None]+v*inv_z[idx,2,None,None]
            hits = np.where((u>=0)&(v>=0)&(w>=0),inv,0)
            winner = hits.argmax(axis=0)
            nearest = np.take_along_axis(hits, winner[None], axis=0)[0]
            tile = buffer[y:y+8,x:x+8]
            visible = nearest > tile
            rgb[y:y+8,x:x+8][visible] = colors[idx[winner[visible]]]
            np.maximum(tile, nearest, out=tile)


class DepthCamera:
    def __init__(self, skin):
        self.scene = [(skin.vertices, skin.faces, (.76,.50,.37))]
        self.scene.extend((v, f, color) for _, v, f, color in furniture(skin))
        self.set_pose([0]*6)
        with np.load(ASSETS / 'ur5.npz') as meshes:
            self.links = [(meshes[k], meshes[k+'_faces']) for k in LINKS]
        self.links.append(probe_mesh())

        materials = [(.32,.65,.85) if k in ('shoulder','wrist2') else (.72,.74,.76) for k in LINKS]
        materials.append((.94,.94,.90))
        self.face_colors = np.concatenate([np.tile(color, (len(faces), 1))
                                           for color, (_, faces) in zip(materials, self.links)])

    def set_pose(self, offsets):
        self.origin, self.rotation = camera_pose(offsets)
        self.background = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
        self.background_rgb = np.full((HEIGHT, WIDTH, 3), 32, dtype=np.uint8)
        for vertices, faces, color in self.scene:
            raster(self.background, vertices, faces, self.background_rgb, color,
                   self.origin, self.rotation)

    def image(self, angles):
        return self.rgbd(angles)[1]

    def rgbd(self, angles):
        frames, _ = forward(angles)
        buffer = self.background.copy()
        vertices, triangles = [], []
        offset = 0
        for (local, faces), frame in zip(self.links, [*frames,frames[-1]]):
            vertices.append(local @ frame[:3,:3].T + frame[:3,3])
            triangles.append(np.asarray(faces)+offset)
            offset += len(local)
        rgb = self.background_rgb.copy()
        raster(buffer, np.concatenate(vertices), np.concatenate(triangles), rgb, self.face_colors, self.origin, self.rotation)
        return rgb, np.divide(1., buffer, out=np.full_like(buffer, np.nan), where=buffer>0)
