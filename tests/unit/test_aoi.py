"""Unit tests for GeoJSON AOI loading, validation, and projection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eoflow.exceptions import ConfigurationError
from eoflow.processing.aoi import load_and_validate_aoi


def _write_geojson(path: Path, payload: dict[str, object]) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_load_valid_feature_collection_with_auto_utm(tmp_path: Path) -> None:
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [-3.655, 40.015],
                            [-3.640, 40.015],
                            [-3.640, 40.025],
                            [-3.655, 40.025],
                            [-3.655, 40.015],
                        ]
                    ],
                },
            }
        ],
    }
    aoi_file = _write_geojson(tmp_path / "valid.geojson", geojson)
    ctx = load_and_validate_aoi(aoi_file, target_crs="AUTO_UTM")

    assert ctx.target_crs == "EPSG:32630"
    assert 1_400_000 < ctx.area_m2 < 1_450_000
    assert ctx.centroid_wgs84 == pytest.approx((-3.6475, 40.02), abs=1e-4)


def test_rejects_self_intersecting_polygon(tmp_path: Path) -> None:
    bowtie = {
        "type": "Polygon",
        "coordinates": [
            [
                [-3.65, 40.01],
                [-3.64, 40.02],
                [-3.64, 40.01],
                [-3.65, 40.02],
                [-3.65, 40.01],
            ]
        ],
    }
    aoi_file = _write_geojson(tmp_path / "bowtie.geojson", bowtie)
    with pytest.raises(ConfigurationError, match="topologically invalid"):
        load_and_validate_aoi(aoi_file, target_crs="EPSG:32630")


def test_rejects_non_polygon_geometry(tmp_path: Path) -> None:
    point = {"type": "Point", "coordinates": [-3.65, 40.02]}
    aoi_file = _write_geojson(tmp_path / "point.geojson", point)
    with pytest.raises(ConfigurationError, match="Unsupported GeoJSON root type"):
        load_and_validate_aoi(aoi_file, target_crs="EPSG:32630")


def test_rejects_non_wgs84_projected_coordinates_in_geojson(tmp_path: Path) -> None:
    projected_poly = {
        "type": "Polygon",
        "coordinates": [
            [
                [444000.0, 4430000.0],
                [445000.0, 4430000.0],
                [445000.0, 4431000.0],
                [444000.0, 4431000.0],
                [444000.0, 4430000.0],
            ]
        ],
    }
    aoi_file = _write_geojson(tmp_path / "utm_in_geojson.geojson", projected_poly)
    with pytest.raises(ConfigurationError, match="outside valid WGS84"):
        load_and_validate_aoi(aoi_file, target_crs="EPSG:32630")


def test_rejects_oversized_aoi(tmp_path: Path) -> None:
    large_poly = {
        "type": "Polygon",
        "coordinates": [
            [
                [-4.0, 39.5],
                [-3.0, 39.5],
                [-3.0, 40.5],
                [-4.0, 40.5],
                [-4.0, 39.5],
            ]
        ],
    }
    aoi_file = _write_geojson(tmp_path / "huge.geojson", large_poly)
    with pytest.raises(ConfigurationError, match="exceeds configured maximum"):
        load_and_validate_aoi(aoi_file, target_crs="EPSG:32630", max_area_km2=50.0)
