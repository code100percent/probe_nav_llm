"""Kinematics and acquisition model, in torso_link metres and radians."""
from collections import deque
from math import ceil, dist, isfinite

import numpy as np


from probe_nav_llm.acoustics import Phantom
from probe_nav_llm.scan_timing import Timing
from probe_nav_llm.patient import patient
from probe_nav_llm.scan_policy import EXPERT, endpoints, position_bin, scan_order


CLEAR = 0.27
INDENTATION = 0.002
HOME = (CLEAR, 0.0, 0.15)
SPEED = Timing().travel_speed_mm_s / 1000


class Scan:
    def __init__(self, skin=None, scores=None, timing=Timing()):
        self.timing = timing
        self.travel_speed = timing.travel_speed_mm_s / 1000
        self.sweep_speed = timing.scan_speed_mm_s / 1000
        self.hold_remaining = 0.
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
            length = sum(dist(a[1], b[1]) for a, b in zip(steps, steps[1:]) if b[0] == 'sweep')
            self.sweep_speed = self.timing.scan_speed_mm_s / 1000
            if self.timing.minimum_sweep_s:
                self.sweep_speed = min(self.sweep_speed, length / self.timing.minimum_sweep_s)
            steps.append(('retract', (CLEAR, *steps[-1][1][1:])))
        self.hold_remaining = self.timing.initial_contact_hold_s
        self.steps = deque(steps)

    def tick(self, dt):
        if not self.steps:
            return False
        self.phase, end = self.steps[0]
        if self.phase == 'sweep' and self.hold_remaining > 1e-9:
            self.phase = 'contact_hold'
            self.hold_remaining -= dt
            return False
        speed = self.sweep_speed if self.phase == 'sweep' else self.travel_speed
        # Carry unused distance across consecutive waypoints to avoid rounding
        # every millimetre of the sweep up to a whole simulation tick.
        budget = speed * dt
        while self.steps and self.steps[0][0] == self.phase:
            end = self.steps[0][1]
            distance = dist(self.tip, end)
            if distance > budget + 1e-12:
                self.tip = tuple(a + (b-a)*budget/distance for a, b in zip(self.tip, end))
                return False
            self.tip = end
            self.steps.popleft()
            budget = max(0., budget-distance)
        if not self.steps:
            self.phase = 'idle'
            return True
        return False
