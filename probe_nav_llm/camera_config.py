"""Shared startup pose for the ROS bridge and camera controls."""
import os
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory

from probe_nav_llm.depth_camera import LIMITS


def camera_defaults():
    path = os.environ.get('PROBE_CAMERA_CONFIG')
    if not path:
        path = Path(get_package_share_directory('probe_nav_llm')) / 'config' / 'camera_pose.yaml'
    with open(path) as stream:
        data = yaml.safe_load(stream)
    keys = ('right_cm', 'head_cm', 'up_cm', 'roll_deg', 'pitch_deg', 'yaw_deg')
    if not isinstance(data, dict) or set(data) != set(keys):
        raise ValueError(f'{path} must contain exactly {", ".join(keys)}')
    for key, limit in zip(keys, LIMITS):
        if type(data[key]) is not int or abs(data[key]) > limit:
            raise ValueError(f'{path}: {key} must be an integer from {-limit} to {limit}')
    return tuple(data[key] for key in keys)
