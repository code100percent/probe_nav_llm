from math import dist
from pathlib import Path

import yaml

import numpy as np
import pytest

from probe_nav_llm.sofa_scan import CLEAR, INDENTATION, HOME, SPEED, Phantom, Scan
from probe_nav_llm.patient import patient
from probe_nav_llm.ur5 import ATTITUDE, solve


def test_scan_and_preempt_to_home():
    scan = Scan()
    scan.target(0.10, 0.08, 0.05)
    q = [0, -1.4, 1.6, -1.6, -1.57, 0]
    contact = patient().height(.065, .04) - INDENTATION
    for _ in range(500):
        before = scan.tip
        scan.tick(0.025)
        assert dist(scan.tip, before) <= SPEED * 0.025 + 1e-12
        q, links, tip = solve(scan.tip, q)
        assert tip == pytest.approx(scan.tip, abs=1e-7)
        assert links[-1][:3, :3] == pytest.approx(ATTITUDE, abs=1e-7)
        if scan.tip[0] == pytest.approx(contact):
            break
    assert scan.tip[0] == pytest.approx(contact)
    scan.target(0, 0, 0.15)
    lateral = scan.tip[1:]
    while scan.tip[0] < CLEAR:
        scan.tick(0.025)
        assert scan.tip[1:] == lateral
    while scan.steps:
        scan.tick(0.025)
    assert scan.tip == HOME


def test_rejected_target_and_repeatable_slice():
    scan = Scan()
    scan.target(0.10, 0.08, 0.05)
    original = list(scan.steps)
    with pytest.raises(ValueError):
        scan.target(float('nan'), 0, 0)
    assert list(scan.steps) == original
    phantom = Phantom()
    contact = patient().height(.08, .05) - INDENTATION
    first = phantom.image((contact, 0.08, 0.05))
    assert np.array_equal(first, phantom.image((contact, 0.08, 0.05)))
    assert not np.array_equal(first, phantom.image((contact, 0.08, 0.06)))


@pytest.mark.parametrize('body', ['male', 'original'])
def test_trained_region_sweeps(body):
    from probe_nav_llm.scan_policy import endpoints, trained_scores

    skin = patient(body)
    scan = Scan(skin, trained_scores())
    config = Path(__file__).parents[1] / 'config' / 'regions.yaml'
    regions = yaml.safe_load(config.read_text())['regions']
    phantom = Phantom(skin)
    q = [0, -1.4, 1.6, -1.6, -1.57, 0]
    for name, region in regions.items():
        if name == 'home':
            continue
        y, z = region['y'], region['z']
        expected = {'abdomen': 'aorta', 'bladder': 'urinary_bladder',
                    'right_kidney': 'kidney_right', 'left_kidney': 'kidney_left'}.get(name, name)
        image, labels = phantom.render((skin.height(y, z)-INDENTATION, y, z))
        assert image.dtype == np.uint8 and image.shape == labels.shape
        assert np.count_nonzero(labels == phantom.names.index(expected)) > 100
        scan.target(.1, y, z)
        points = endpoints(y, z)
        reached = []
        for phase, (x, lateral, superior) in scan.steps:
            if phase in ('lower', 'sweep'):
                assert skin.height(lateral, superior) - x == pytest.approx(INDENTATION)
                for i in np.flatnonzero(np.linalg.norm(points - (lateral, superior), axis=1) < 1e-9):
                    reached.append(i)
        swept = {a//2 for a,b in zip(reached, reached[1:]) if b == (a ^ 1)}
        assert swept == {0,1,2}
        assert scan.steps[-1][0] == 'retract'
        while scan.steps:
            scan.tick(.025)
            q, _, tip = solve(scan.tip, q)
            assert dist(tip, scan.tip) < 1e-7


def test_patient_side_of_scan_windows():
    from probe_nav_llm.scan_policy import endpoints
    config = Path(__file__).parents[1] / 'config' / 'regions.yaml'
    regions = yaml.safe_load(config.read_text())['regions']
    for name, sign in [('right_kidney', -1), ('liver', -1), ('left_kidney', 1), ('heart', 1)]:
        region = regions[name]
        assert np.all(sign * endpoints(region['y'], region['z'])[:, 0] > 0)


def test_flange_roll_changes_the_anatomical_slice():
    from scipy.spatial.transform import Rotation

    phantom = Phantom()
    tip = (phantom.skin.height(-.11, .17)-INDENTATION, -.11, .17)
    q = [0, -1.4, 1.6, -1.6, -1.57, 0]
    first, mask = phantom.render(tip)
    rolled = ATTITUDE @ Rotation.from_euler('z', 90, degrees=True).as_matrix()
    _, frames, actual = solve(tip, q, rolled)
    assert actual == pytest.approx(tip, abs=1e-7)
    assert frames[-1][:3, :3] == pytest.approx(rolled, abs=1e-7)
    second, rotated = phantom.render(actual, frames[-1][:3, :3])
    assert np.count_nonzero(mask != rotated) > 1000
    assert np.mean(np.abs(first.astype(float) - second)) > 5
    _, moved = phantom.render((tip[0], tip[1], tip[2]+.01))
    assert np.count_nonzero(mask != moved) > 100
    assert np.array_equal(first, phantom.image(tip))
