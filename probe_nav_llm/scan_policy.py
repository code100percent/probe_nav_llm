"""A learned ordering and direction policy for three ultrasound sweep lines."""
from functools import lru_cache

import numpy as np

from probe_nav_llm.patient import ASSETS

ROWS = 3
ACTIONS = 2 * ROWS
# 0/1 = lower row from left/right, 2/3 = middle row, 4/5 = upper row.
EXPERT = (0, 3, 4)
SHAPE = (8, 6, ACTIONS)
CHECKPOINT = ASSETS / 'scan_policy.npz'


def endpoints(y, z):
    return np.array([(y + dy, z + dz) for dz in (-.010, 0., .010)
                     for dy in (-.015, .015)])


def position_bin(tip_yz, points):
    return int(np.argmin(np.linalg.norm(points - tip_yz, axis=1)))


def available(mask):
    return [a for a in range(ACTIONS) if not mask & (1 << (a // 2))]


def greedy_action(scores, mask, location):
    actions = available(mask)
    return actions[np.argmax(scores[mask, location, actions])]


@lru_cache(maxsize=1)
def trained_scores():
    with np.load(CHECKPOINT, allow_pickle=False) as data:
        scores = data['q']
    if scores.shape != SHAPE or not np.isfinite(scores).all():
        raise ValueError('Invalid scan policy checkpoint')
    return scores


def scan_order(scores, location):
    mask = 0
    order = []
    while mask != 7:
        action = greedy_action(scores, mask, location)
        order.append(action)
        mask |= 1 << (action // 2)
        location = action ^ 1
    return order
