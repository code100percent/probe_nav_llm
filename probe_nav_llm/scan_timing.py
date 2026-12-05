"""Shared timing settings for SOFA motion and ROS image retention."""
from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Timing:
    travel_speed_mm_s: float = 60
    scan_speed_mm_s: float = 10
    minimum_sweep_s: float = 15
    initial_contact_hold_s: float = 2
    final_image_hold_s: float = 5

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f'{field.name} must be a finite nonnegative number')
            if field.name.endswith('_mm_s') and value == 0:
                raise ValueError(f'{field.name} must be positive')

    @classmethod
    def load(cls, path):
        return cls(**yaml.safe_load(Path(path).read_text()))


class ImageHold:
    """Leave the last frame displayed without publishing stale data as live."""
    def __init__(self, seconds):
        self.duration = round(seconds * 1e9)
        self.deadline = None

    def clear_due(self, contact, now_ns):
        if contact:
            self.deadline = now_ns + self.duration
        elif self.deadline is not None and now_ns >= self.deadline:
            self.deadline = None
            return True
        return False
