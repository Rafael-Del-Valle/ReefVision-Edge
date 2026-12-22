import base64

import cv2
import numpy as np
import pytest

from reefvision_edge.spatial_cloud import cloud
from reefvision_edge.spatial_geometry import Geometry
from test_spatial_geometry import reference_profile


def test_dense_maps_report_consistent_reference_plane_and_invalidity():
    g = Geometry(reference_profile())
    a = np.random.default_rng(43).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    b = np.zeros_like(a)
    b[:, :-40] = a[:, 40:]
    got = cloud(g, a, b, "dense", min_range_m=1.7, max_depth_m=2.6)
    maps = got["diagnostic_maps"]
    assert maps["valid_pixels"] > 50000 and maps["median_disparity_px"] == pytest.approx(
        40, abs=0.25
    )
    assert maps["median_depth_m"] == pytest.approx(1.86, abs=0.02)
    for key in ("depth", "disparity", "relative_depth_sigma"):
        image = cv2.imdecode(
            np.frombuffer(base64.b64decode(maps[key]["png"]), np.uint8), cv2.IMREAD_UNCHANGED
        )
        assert image.shape == (480, 640, 4)
        assert np.count_nonzero(image[:, :, 3]) == maps["valid_pixels"]
    assert (
        cloud(g, a, b, "dense", min_range_m=5, max_depth_m=6)["diagnostic_maps"]["valid_pixels"]
        == 0
    )
    with pytest.raises(ValueError, match="range"):
        cloud(g, a, b, "sparse", min_range_m=2, max_depth_m=1)
