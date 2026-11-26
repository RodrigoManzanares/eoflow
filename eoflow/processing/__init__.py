"""Geospatial CRS, AOI, and raster preprocessing modules."""

from __future__ import annotations

from eoflow.processing.aoi import AOIContext, load_and_validate_aoi
from eoflow.processing.crs import estimate_utm_crs, parse_crs, reproject_geometry
from eoflow.processing.raster import (
    AcquisitionMaskStats,
    AlignedAcquisition,
    PreprocessedPair,
    ReferenceGrid,
    build_aoi_raster_mask,
    build_reference_grid,
    preprocess_acquisition,
    preprocess_pair,
    resolve_radiometric_offset,
    validate_grid_compatibility,
)

__all__ = [
    "AOIContext",
    "AcquisitionMaskStats",
    "AlignedAcquisition",
    "PreprocessedPair",
    "ReferenceGrid",
    "build_aoi_raster_mask",
    "build_reference_grid",
    "estimate_utm_crs",
    "load_and_validate_aoi",
    "parse_crs",
    "preprocess_acquisition",
    "preprocess_pair",
    "reproject_geometry",
    "resolve_radiometric_offset",
    "validate_grid_compatibility",
]
