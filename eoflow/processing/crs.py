"""Coordinate Reference System (CRS) parsing, UTM selection, and geometry reprojection."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import shapely
from pyproj import CRS, Transformer
from pyproj.aoi import AreaOfInterest
from pyproj.database import query_utm_crs_info
from pyproj.exceptions import CRSError
from shapely.geometry.base import BaseGeometry

from eoflow.exceptions import ConfigurationError


def parse_crs(crs_input: str) -> CRS:
    """Parse a user-supplied CRS string (e.g. 'EPSG:32630') into a pyproj.CRS."""
    try:
        return CRS.from_user_input(crs_input)
    except CRSError as exc:
        raise ConfigurationError(f"Invalid CRS definition '{crs_input}': {exc}") from exc


def estimate_utm_crs(lon: float, lat: float) -> CRS:
    """Determine the standard WGS84 UTM CRS for a given WGS84 (lon, lat) coordinate."""
    if not (-180.0 <= lon <= 180.0):
        raise ConfigurationError(f"Longitude {lon} is outside valid WGS84 range [-180, 180].")
    if not (-80.0 <= lat <= 84.0):
        raise ConfigurationError(
            f"Latitude {lat} is outside standard UTM zone coverage [-80, 84]. "
            "Specify an explicit polar/local projected target_crs."
        )

    utm_matches = query_utm_crs_info(
        datum_name="WGS 84",
        area_of_interest=AreaOfInterest(
            west_lon_degree=lon,
            south_lat_degree=lat,
            east_lon_degree=lon,
            north_lat_degree=lat,
        ),
    )
    if not utm_matches:
        raise ConfigurationError(f"Unable to determine UTM zone for lon={lon}, lat={lat}.")

    return CRS.from_epsg(int(utm_matches[0].code))


def reproject_geometry(
    geometry: BaseGeometry,
    source_crs: str | CRS,
    target_crs: str | CRS,
) -> BaseGeometry:
    """Reproject a Shapely geometry between two CRSs enforcing (x, y) / (lon, lat) axis order."""
    src = source_crs if isinstance(source_crs, CRS) else parse_crs(source_crs)
    dst = target_crs if isinstance(target_crs, CRS) else parse_crs(target_crs)

    if src == dst:
        return geometry

    transformer = Transformer.from_crs(src, dst, always_xy=True)

    def _transform_coords(coords: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        xs, ys = transformer.transform(coords[:, 0], coords[:, 1])
        return np.column_stack([xs, ys])

    return shapely.transform(geometry, _transform_coords)
