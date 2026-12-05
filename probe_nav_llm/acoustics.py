"""CPU pulse-echo approximation in a fixed, CT-segmented torso atlas."""
from functools import lru_cache

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from probe_nav_llm.patient import ASSETS, patient
from probe_nav_llm.ur5 import ATTITUDE

# Illustrative impedance (MRayl), attenuation (dB/cm/MHz), scatter amplitude.
# Whole-organ masks do not resolve chambers, renal cortex or vascular detail.
MEDIA = {
    'tissue': (1.58, .55, .8), 'liver': (1.65, .5, .65),
    'kidney_right': (1.62, .8, .46), 'kidney_left': (1.62, .8, .46),
    'heart': (1.66, .52, .48), 'urinary_bladder': (1.49, .02, .025),
    'spleen': (1.64, .45, .6), 'pancreas': (1.61, .55, .9),
    'stomach': (1.54, .7, .35), 'colon': (1.55, .9, 1.05),
    'small_bowel': (1.56, .7, .86), 'aorta': (1.61, .16, .09),
    'inferior_vena_cava': (1.61, .16, .09),
    'lung_lower_lobe_left': (.35, 8., .15), 'lung_lower_lobe_right': (.35, 8., .15),
}
# Torso superior coordinate, source slice, lateral midline and mm per voxel.
# Source index increases toward the right kidney. Fit once, independent of commands.
LANDMARKS = np.array([[-.11, 450, 164, 1.8], [-.02, 505, 164, 1.8],
                      [.135, 606, 163, 1.95], [.18, 639, 163, 2.0],
                      [.245, 692, 164, 1.55], [.39, 747, 170, 1.65],
                      [.57, 835, 170, 1.65]])
DEPTH = .175
SAMPLES, BEAMS = 224, 144
ANGLE = np.deg2rad(31)
RADIUS = .024


@lru_cache(maxsize=1)
def atlas():
    with np.load(ASSETS / 'torso_atlas.npz') as data:
        volume = data['labels']
        names = data['names'].tolist()
    # A fixed scatter field makes nearby slices correlated and revisits repeatable.
    scatter = np.random.default_rng(741).integers(-127, 128, volume.shape, dtype=np.int8)
    return volume, scatter, names


@lru_cache(maxsize=2)
def surfaces(skin):
    """Rasterize anterior and posterior mesh intersections at 2 mm spacing."""
    lo = np.full((251, 351), np.inf, np.float32)
    hi = -lo.copy()
    vertices = skin.vertices.astype(float).copy()
    vertices[:, 1:] = (vertices[:, 1:] + [.25, .12]) * 500
    triangles = vertices[skin.faces]
    lower = np.maximum(np.ceil(triangles[:, :, 1:].min(1)).astype(int), 0)
    upper = np.minimum(np.floor(triangles[:, :, 1:].max(1)).astype(int), np.array(lo.shape)-1)
    count = np.maximum(upper-lower+1, 0)
    sizes = count.prod(axis=1)
    ids = np.repeat(np.arange(len(sizes)), sizes)
    offset = np.arange(len(ids)) - np.repeat(np.cumsum(sizes)-sizes, sizes)
    i = lower[ids, 0] + offset // count[ids, 1]
    j = lower[ids, 1] + offset % count[ids, 1]
    a, b, c = triangles[ids].transpose(1, 2, 0)
    b, c = b-a, c-a
    det = b[1]*c[2] - b[2]*c[1]
    inv = np.divide(1., det, out=np.zeros_like(det), where=abs(det) > 1e-10)
    u = ((i-a[1])*c[2] - (j-a[2])*c[1])*inv
    v = ((j-a[2])*b[1] - (i-a[1])*b[2])*inv
    hit = (inv != 0) & (u >= 0) & (v >= 0) & (u+v <= 1)
    x = (a[0] + u*b[0] + v*c[0])[hit]
    np.minimum.at(lo, (i[hit], j[hit]), x)
    np.maximum.at(hi, (i[hit], j[hit]), x)
    return lo, hi


class Phantom:
    def __init__(self, skin=None):
        self.skin = patient() if skin is None else skin
        self.lo, self.hi = surfaces(self.skin)
        self.volume, self.scatter, self.names = atlas()
        self.media = np.array([MEDIA[key] for key in self.names], np.float32).T
        theta = np.linspace(-ANGLE, ANGLE, BEAMS, dtype=np.float32)
        self.depth = np.linspace(0, DEPTH, SAMPLES, dtype=np.float32)[:, None]
        self.lateral = (self.depth+RADIUS)*np.sin(theta)
        self.axial = (self.depth+RADIUS)*np.cos(theta)-RADIUS
        # Cartesian scan conversion with equal pixel spacing on both axes.
        z, y = np.mgrid[:280, :336].astype(np.float32)
        y = (y-167.5)*DEPTH/279
        z = z*DEPTH/279 + RADIUS
        self.map_x = (np.arctan2(y, z)/ANGLE+1)*.5*(BEAMS-1)
        self.map_y = (np.hypot(y, z)-RADIUS)*(SAMPLES-1)/DEPTH

    def render(self, tip, attitude=ATTITUDE):
        x, y, z = [float(tip[i]) + self.lateral*float(attitude[i, 0]) +
                   self.axial*float(attitude[i, 2]) for i in range(3)]
        ij = [(y+.25)*500, (z+.12)*500]
        front = map_coordinates(self.hi, ij, order=0, cval=-np.inf)
        back = map_coordinates(self.lo, ij, order=0, cval=np.inf)
        inside = (x <= front) & (x >= back)
        k, mid, scale = [np.interp(z, LANDMARKS[:, 0], col) for col in LANDMARKS.T[1:]]
        # Fit anterior/posterior extent to each skin mesh. Keep a superficial layer.
        fraction = np.divide(front-x, front-back, out=np.zeros_like(x), where=inside & (front > back))
        coords = np.array([mid-40-y*1000/scale, 205-205*fraction, k-450], np.float32)
        labels = map_coordinates(self.volume, coords, order=0)
        labels[~inside] = 0
        impedance, loss, amplitude = self.media[:, labels]
        noise = map_coordinates(self.scatter, coords, order=1, output=np.float32)/40
        # Normal-incidence pressure reflection, cumulative transmission and two-way
        # loss along each 3.5 MHz beam. Partial time-gain compensation with depth.
        prev = np.vstack((impedance[:1], impedance[:-1]))
        reflection = (impedance-prev)/(impedance+prev)
        transmission = np.cumprod(1-reflection**2, axis=0)
        db = 2*3.5*100*DEPTH/(SAMPLES-1)*np.cumsum(loss, axis=0)
        gain = transmission * 10**((self.depth*260-db)/20)
        rf = (noise*amplitude + 240*reflection)*gain*inside
        # Finite beam width, local RMS envelope and 48 dB log compression.
        rf = cv2.GaussianBlur(rf, (5, 3), 1.0, sigmaY=.48)
        envelope = np.sqrt(cv2.GaussianBlur(rf*rf, (3, 5), .6, sigmaY=.85))
        pixels = np.clip(255 + (255*20/48)*np.log10(np.maximum(envelope, 1e-6)/4), 0, 255)
        gray = cv2.remap(pixels.astype(np.uint8), self.map_x, self.map_y, cv2.INTER_LINEAR)
        mask = cv2.remap(labels, self.map_x, self.map_y, cv2.INTER_NEAREST)
        return gray, mask

    def image(self, tip, attitude=ATTITUDE):
        return self.render(tip, attitude)[0]
