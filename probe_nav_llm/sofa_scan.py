"""Kinematics and acquisition model, in torso_link metres and radians."""
from collections import deque
from math import ceil, dist, isfinite

import numpy as np


from probe_nav_llm.patient import patient
from probe_nav_llm.scan_policy import EXPERT, endpoints, position_bin, scan_order


CLEAR = 0.27
INDENTATION = 0.002
HOME = (CLEAR, 0.0, 0.15)
SPEED = 0.06


class Scan:
    def __init__(self, skin=None, scores=None):
        self.scores = scores
        self.skin = patient() if skin is None else skin
        self.tip = HOME
        self.steps = deque()
        self.phase = 'idle'

    def target(self, x, y, z):
        if not all(map(isfinite, (x, y, z))) or abs(y) > 0.17 or not -0.10 <= z <= 0.42:
            raise ValueError('Target outside phantom scan area')
        steps = [('lift', (CLEAR, *self.tip[1:]))]
        if dist((x, y, z), (0.0, *HOME[1:])) < 1e-9:
            steps.append(('home', HOME))
        else:
            points = endpoints(y, z)
            order = EXPERT if self.scores is None else scan_order(
                self.scores, position_bin(self.tip[1:], points))
            path = [points[index] for action in order for index in (action, action ^ 1)]
            start, *corners = path
            skin = self.skin
            steps.extend([('approach', (CLEAR, *start)),
                          ('lower', (skin.height(*start) - INDENTATION, *start))])
            for end in corners:
                count = ceil(dist(start, end) / 0.001)
                for lateral, superior in np.linspace(start, end, count+1)[1:]:
                    depth = skin.height(lateral, superior) - INDENTATION
                    steps.append(('sweep', (depth, lateral, superior)))
                start = end
            steps.append(('retract', (CLEAR, *steps[-1][1][1:])))
        self.steps = deque(steps)

    def tick(self, dt):
        if not self.steps:
            return False
        self.phase, end = self.steps[0]
        distance = dist(self.tip, end)
        if distance <= SPEED * dt:
            self.tip = end
            self.steps.popleft()
            if not self.steps:
                self.phase = 'idle'
                return True
        else:
            self.tip = tuple(a + (b-a) * SPEED * dt / distance for a, b in zip(self.tip, end))
        return False


class Phantom:
    """Fixed scatterer texture with synthetic targets under the configured windows, sampled in Y/depth."""
    def __init__(self, skin=None, regions=None):
        self.skin = patient() if skin is None else skin
        self.inclusions = [(r['y'], r['z']) for name, r in (regions or {}).items()
                           if name not in ('home', 'abdomen')]
        self.texture = np.random.default_rng(7).rayleigh(39, (80, 192, 240)).astype(np.float32)

    def image(self, tip):
        x, y, z = tip
        depth = (self.skin.height(y, z) - x) + np.arange(80)[:, None] * 0.001
        lateral = y + np.linspace(-0.03, 0.03, 96)
        iy = np.clip(np.rint((lateral + 0.24) / 0.0025).astype(int), 0, 191)
        iz = int(np.clip(round((z + 0.14) / 0.0025), 0, self.texture.shape[2]-1))
        ix = np.clip(np.rint(depth / 0.001).astype(int), 0, 79)
        echo = self.texture[ix, iy, iz]
        for cy, cz in self.inclusions:
            radius = ((lateral-cy)/0.025)**2 + ((z-cz)/0.025)**2 + ((depth-0.04)/0.016)**2
            echo *= np.where(radius < 1, 0.35, 1)
            echo += np.where(abs(radius-1) < 0.10, 70, 0)
        return np.clip(echo * np.exp(-8*depth), 0, 255).astype(np.uint8)
