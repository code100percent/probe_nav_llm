import numpy as np
import pytest

from probe_nav_llm.depth_camera import CX, CY, FOCAL, DepthCamera
from probe_nav_llm.patient import BODY_MODELS, patient
from probe_nav_llm.perception import NAMES, annotate, segment


@pytest.mark.parametrize('body', BODY_MODELS)
def test_visible_regions(body):
    camera = DepthCamera(patient(body))
    camera.set_pose([-14, 37, -28, 13, -19, 10])
    rgb, depth = camera.rgbd(np.zeros(6))
    k = [FOCAL, 0, CX, 0, FOCAL, CY]
    labels = segment(rgb, depth, k, camera.origin, camera.rotation)
    for name in ('Head', 'Chest', 'Abdomen', 'Right arm'):
        assert np.count_nonzero(labels == NAMES.index(name)) >= 12
    assert np.all(labels[~np.isfinite(depth)] == -1)
    assert annotate(rgb, labels).dtype == np.uint8
    depth[:] = np.nan
    assert np.all(segment(rgb, depth, k, camera.origin, camera.rotation) == -1)


@pytest.mark.parametrize('z, part', [(.3, 'arm'), (-.12, 'hand'), (-.5, 'leg'), (-.8, 'foot')])
def test_patient_sides(z, part):
    rgb = np.full((1, 2, 3), [193, 127, 94], np.uint8)
    k = [2., 0., .5, 0., 1., 0.]
    # Map the two camera rays to scene Y = -0.25 and +0.25 metres.
    rotation = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
    labels = segment(rgb, np.ones((1, 2)), k, np.array([-.8, 0., z]), rotation)
    assert [NAMES[i] for i in labels[0]] == ['Right ' + part, 'Left ' + part]
