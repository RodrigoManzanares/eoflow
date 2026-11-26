"""Unit tests for CRS parsing, UTM estimation, and geometry reprojection."""

from __future__ import annotations

import pytest
from shapely.geometry import Point

from eoflow.exceptions import ConfigurationError
from eoflow.processing.crs import estimate_utm_crs, parse_crs, reproject_geometry


def test_parse_valid_epsg() -> None:
    crs = parse_crs("EPSG:32630")
    assert crs.to_epsg() == 32630
    assert crs.is_projected


def test_parse_invalid_crs_raises() -> None:
    with pytest.raises(ConfigurationError, match="Invalid CRS definition"):
        parse_crs("EPSG:99999999")


@pytest.mark.parametrize(
    ("lon", "lat", "expected_epsg"),
    [
        (-3.65, 40.02, 32630),  # Central Spain -> UTM 30N
        (2.17, 41.38, 32631),  # Barcelona -> UTM 31N
        (-58.38, -34.60, 32721),  # Buenos Aires -> UTM 21S
    ],
)
def test_estimate_utm_crs(lon: float, lat: float, expected_epsg: int) -> None:
    crs = estimate_utm_crs(lon, lat)
    assert crs.to_epsg() == expected_epsg


def test_estimate_utm_rejects_polar_latitudes() -> None:
    with pytest.raises(ConfigurationError, match="outside standard UTM zone coverage"):
        estimate_utm_crs(0.0, 86.0)


def test_reproject_geometry_preserves_xy_axis_order() -> None:
    pt_wgs84 = Point(-3.65, 40.02)
    pt_utm = reproject_geometry(pt_wgs84, "EPSG:4326", "EPSG:32630")
    # UTM Zone 30N coordinates for Aranjuez (~444,500 E, ~4,430,200 N)
    assert 440_000 < pt_utm.x < 450_000
    assert 4_425_000 < pt_utm.y < 4_435_000
