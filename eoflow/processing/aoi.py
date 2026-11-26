"""GeoJSON Area of Interest (AOI) ingestion, topological validation, and projection."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from shapely import force_2d
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.validation import explain_validity

from eoflow.exceptions import ConfigurationError
from eoflow.models.common import BoundingBox
from eoflow.processing.crs import estimate_utm_crs, parse_crs, reproject_geometry

WGS84_EPSG = "EPSG:4326"


@dataclass(frozen=True)
class AOIContext:
    """Validated AOI representation in both WGS84 and the target projected CRS."""

    source_path: Path
    geometry_wgs84: Polygon | MultiPolygon
    geometry_projected: Polygon | MultiPolygon
    target_crs: str
    bbox_wgs84: BoundingBox
    bbox_projected: BoundingBox
    centroid_wgs84: tuple[float, float]
    area_m2: float

    @property
    def area_hectares(self) -> float:
        """Return AOI area in hectares (1 ha = 10,000 m²)."""
        return self.area_m2 / 10_000.0

    @property
    def area_km2(self) -> float:
        """Return AOI area in square kilometers."""
        return self.area_m2 / 1_000_000.0


def _extract_polygonal_geometry(geojson_data: dict[str, Any], source: Path) -> BaseGeometry:
    """Extract a 2D polygonal geometry from a GeoJSON FeatureCollection, Feature, or Geometry."""
    geojson_type = geojson_data.get("type")

    if geojson_type == "FeatureCollection":
        features = geojson_data.get("features")
        if not isinstance(features, list) or not features:
            raise ConfigurationError(f"AOI FeatureCollection in '{source}' contains no features.")
        geometries: list[BaseGeometry] = []
        for idx, feature in enumerate(features):
            if not isinstance(feature, dict) or feature.get("type") != "Feature":
                raise ConfigurationError(f"Invalid GeoJSON Feature at index {idx} in '{source}'.")
            raw_geom = feature.get("geometry")
            if not isinstance(raw_geom, dict):
                raise ConfigurationError(f"Feature {idx} in '{source}' has null/invalid geometry.")
            geometries.append(force_2d(shape(raw_geom)))
        return unary_union(geometries)

    if geojson_type == "Feature":
        raw_geom = geojson_data.get("geometry")
        if not isinstance(raw_geom, dict):
            raise ConfigurationError(f"GeoJSON Feature in '{source}' has null/invalid geometry.")
        return force_2d(shape(raw_geom))

    if geojson_type in {"Polygon", "MultiPolygon"}:
        return force_2d(shape(geojson_data))

    raise ConfigurationError(
        f"Unsupported GeoJSON root type '{geojson_type}' in '{source}'. "
        "Expected FeatureCollection, Feature, Polygon, or MultiPolygon."
    )


def load_and_validate_aoi(
    aoi_path: Path,
    target_crs: str = "AUTO_UTM",
    max_area_km2: float = 250.0,
) -> AOIContext:
    """Load a GeoJSON AOI, validate geometry & WGS84 coordinates, and project to target CRS."""
    if not aoi_path.exists():
        raise ConfigurationError(f"AOI GeoJSON file not found: {aoi_path}")
    if not aoi_path.is_file():
        raise ConfigurationError(f"AOI path is not a file: {aoi_path}")

    try:
        payload = json.loads(aoi_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"Failed to parse AOI GeoJSON '{aoi_path}': {exc}") from exc

    if not isinstance(payload, dict):
        raise ConfigurationError(f"AOI file '{aoi_path}' must contain a JSON object.")

    geom_wgs84 = _extract_polygonal_geometry(payload, aoi_path)

    if geom_wgs84.is_empty:
        raise ConfigurationError(f"AOI geometry in '{aoi_path}' is empty.")

    if not isinstance(geom_wgs84, Polygon | MultiPolygon):
        raise ConfigurationError(
            f"AOI geometry in '{aoi_path}' must be Polygon or MultiPolygon "
            f"(got {geom_wgs84.geom_type})."
        )

    if not geom_wgs84.is_valid:
        reason = explain_validity(geom_wgs84)
        raise ConfigurationError(f"AOI geometry in '{aoi_path}' is topologically invalid: {reason}")

    min_lon, min_lat, max_lon, max_lat = geom_wgs84.bounds
    if not (min_lon >= -180.0 and max_lon <= 180.0 and min_lat >= -90.0 and max_lat <= 90.0):
        raise ConfigurationError(
            f"AOI coordinates in '{aoi_path}' fall outside valid WGS84 (EPSG:4326) bounds "
            f"[lon: {min_lon:.4f}..{max_lon:.4f}, lat: {min_lat:.4f}..{max_lat:.4f}]. "
            "GeoJSON files must use WGS84 (longitude, latitude) coordinates."
        )

    centroid = geom_wgs84.centroid
    centroid_lon, centroid_lat = float(centroid.x), float(centroid.y)

    if target_crs.strip().upper() == "AUTO_UTM":
        resolved_crs_obj = estimate_utm_crs(centroid_lon, centroid_lat)
        epsg_code = resolved_crs_obj.to_epsg()
        resolved_crs = f"EPSG:{epsg_code}" if epsg_code is not None else resolved_crs_obj.to_wkt()
    else:
        resolved_crs_obj = parse_crs(target_crs)
        epsg_code = resolved_crs_obj.to_epsg()
        resolved_crs = f"EPSG:{epsg_code}" if epsg_code is not None else target_crs.strip()

    geom_projected = reproject_geometry(geom_wgs84, WGS84_EPSG, resolved_crs_obj)
    if not isinstance(geom_projected, Polygon | MultiPolygon) or not geom_projected.is_valid:
        raise ConfigurationError(
            f"Reprojected AOI geometry in '{resolved_crs}' became invalid or non-polygonal."
        )

    area_m2 = float(geom_projected.area)
    if area_m2 <= 0.0:
        raise ConfigurationError(f"AOI projected area is zero in '{resolved_crs}'.")

    area_km2 = area_m2 / 1_000_000.0
    if area_km2 > max_area_km2:
        raise ConfigurationError(
            f"AOI area ({area_km2:.2f} km²) exceeds configured maximum ({max_area_km2:.2f} km²)."
        )

    p_minx, p_miny, p_maxx, p_maxy = geom_projected.bounds

    return AOIContext(
        source_path=aoi_path,
        geometry_wgs84=geom_wgs84,
        geometry_projected=geom_projected,
        target_crs=resolved_crs,
        bbox_wgs84=BoundingBox(min_x=min_lon, min_y=min_lat, max_x=max_lon, max_y=max_lat),
        bbox_projected=BoundingBox(min_x=p_minx, min_y=p_miny, max_x=p_maxx, max_y=p_maxy),
        centroid_wgs84=(centroid_lon, centroid_lat),
        area_m2=area_m2,
    )
