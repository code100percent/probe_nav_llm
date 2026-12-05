from pathlib import Path

import numpy as np
import yaml

from probe_nav_llm.ultrasound_reference import ReferenceDisplay
from probe_nav_llm.sofa_scan import Scan


def test_reference_selection_and_retraction():
    regions = yaml.safe_load((Path(__file__).parents[1] / 'config/regions.yaml').read_text())['regions']
    display = ReferenceDisplay(regions)
    scan = Scan()
    for name, region in regions.items():
        if name == 'home':
            continue
        scan.target(**region)
        for phase, tip in scan.steps:
            contact = phase in ('lower', 'sweep')
            frame = display.update(tip, contact, 0)
            if contact:
                assert display.active == name
                assert frame.shape == (480, 640) and frame.dtype == np.uint8
                assert frame[52:].any()
                if name == 'heart':
                    assert not np.array_equal(frame, display.update(tip, True, 90))
            else:
                assert frame is None
    assert display.update((0, 0, .30), True, 100) is None
