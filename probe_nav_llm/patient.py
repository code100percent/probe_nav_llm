"""Anterior skin intersections in torso_link, shared by rendering and acquisition."""
from functools import lru_cache
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).parent / 'assets'


BODY_MODELS = {'male': 'male.npz', 'original': 'patient.npz'}
DEFAULT_BODY = 'male'


class Patient:
    def __init__(self, body):
        if body not in BODY_MODELS:
            raise ValueError(f"Unknown body {body!r}. Choose from {', '.join(BODY_MODELS)}.")
        with np.load(ASSETS / BODY_MODELS[body]) as data:
            self.vertices = data['vertices']
            self.faces = data['faces']
        triangles = self.vertices[self.faces].astype(float)
        self.a = triangles[:, 0]
        self.b = triangles[:, 1] - self.a
        self.c = triangles[:, 2] - self.a
        det = self.b[:, 1]*self.c[:, 2] - self.b[:, 2]*self.c[:, 1]
        self.inv = np.divide(1, det, out=np.zeros_like(det), where=abs(det) > 1e-12)
        self.bins = {}
        lower = np.floor(triangles[:, :, 1:].min(axis=1)*50).astype(int)
        upper = np.floor(triangles[:, :, 1:].max(axis=1)*50).astype(int)
        for i, ((y0, z0), (y1, z1)) in enumerate(zip(lower, upper)):
            for y in range(y0, y1+1):
                for z in range(z0, z1+1):
                    self.bins.setdefault((y, z), []).append(i)

    def height(self, y, z, *, posterior=False):
        """Skin height on the probe side, or on the mattress side when posterior."""
        ids = self.bins.get((int(np.floor(y*50)), int(np.floor(z*50))), [])
        dy, dz = y-self.a[ids, 1], z-self.a[ids, 2]
        u = (dy*self.c[ids, 2] - dz*self.c[ids, 1])*self.inv[ids]
        v = (dz*self.b[ids, 1] - dy*self.b[ids, 2])*self.inv[ids]
        hit = (self.inv[ids] != 0) & (u >= -1e-9) & (v >= -1e-9) & (u+v <= 1+1e-9)
        if not hit.any():
            raise ValueError('Raster extends beyond the patient skin')
        heights = (self.a[ids, 0]+u*self.b[ids, 0]+v*self.c[ids, 0])[hit]
        return float(heights.min() if posterior else heights.max())


@lru_cache(maxsize=len(BODY_MODELS))
def patient(body=DEFAULT_BODY):
    return Patient(body)
