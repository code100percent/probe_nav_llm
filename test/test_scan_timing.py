from pathlib import Path

import pytest

from probe_nav_llm.scan_timing import ImageHold, Timing
from probe_nav_llm.sofa_scan import Scan


def test_configured_sweep_and_preemption():
    timing = Timing.load(Path(__file__).parents[1] / 'config/scan_config.yaml')
    scan = Scan(timing=timing)
    scan.target(.22, -.085, .245)
    durations = {'contact_hold': 0, 'sweep': 0}
    while scan.steps:
        scan.tick(.025)
        if scan.phase in durations:
            durations[scan.phase] += .025
    assert durations == pytest.approx({'contact_hold': 2, 'sweep': 15}, abs=.026)
    scan.target(.22, -.085, .245)
    while scan.phase != 'contact_hold':
        scan.tick(.025)
    scan.target(0, 0, .15)
    scan.tick(.025)
    assert scan.phase == 'lift'


def test_speed_and_hold_overrides():
    scan = Scan(timing=Timing(30, 5, 0, 0, 0))
    scan.target(.22, -.085, .245)
    assert scan.sweep_speed == .005
    assert scan.travel_speed == .03
    assert scan.hold_remaining == 0
    with pytest.raises(ValueError):
        Timing(scan_speed_mm_s=0)
    with pytest.raises(ValueError):
        Timing(initial_contact_hold_s=-1)


def test_clear_once_and_reset_on_new_contact():
    hold = ImageHold(5)
    assert not hold.clear_due(False, 0)
    assert not hold.clear_due(True, 0)
    assert not hold.clear_due(False, 4_999_999_999)
    assert not hold.clear_due(True, 5_000_000_000)
    assert not hold.clear_due(False, 6_000_000_000)
    assert hold.clear_due(False, 10_000_000_000)
    assert not hold.clear_due(False, 11_000_000_000)
