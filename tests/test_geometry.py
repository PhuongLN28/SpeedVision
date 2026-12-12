import numpy as np

from speedvision.config import RoiConfig
from speedvision.geometry import RoadPlane, ground_point


def make_plane():
    # Hinh thang (phoi canh) bieu dien hinh chu nhat 4 m x 20 m
    roi = RoiConfig(points=[[100, 900], [900, 900], [600, 100], [400, 100]], width_m=4.0, length_m=20.0)
    return RoadPlane.from_roi(roi)


def test_corners_map_to_rectangle():
    p = make_plane()
    m = p.to_metric(np.array([[100, 900], [900, 900], [600, 100], [400, 100]]))
    np.testing.assert_allclose(m, [[0, 0], [4, 0], [4, 20], [0, 20]], atol=1e-6)


def test_roundtrip():
    p = make_plane()
    pts = np.array([[1.0, 3.0], [2.5, 17.0]])
    np.testing.assert_allclose(p.to_metric(p.to_pixel(pts)), pts, atol=1e-6)


def test_contains():
    p = make_plane()
    assert p.contains_metric(np.array([[2, 10]]))[0]
    assert not p.contains_metric(np.array([[2, 25]]))[0]


def test_ground_point():
    gp = ground_point(np.array([[10, 20, 30, 60]]))
    np.testing.assert_allclose(gp, [[20, 60]])
