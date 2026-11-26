"""Core enumerations and shared geospatial value objects."""

from __future__ import annotations

from enum import IntEnum, StrEnum

from pydantic import BaseModel, ConfigDict, model_validator


class ResamplingMethod(StrEnum):
    """Supported raster resampling strategies for continuous reflectance bands."""

    NEAREST = "nearest"
    BILINEAR = "bilinear"
    CUBIC = "cubic"


class ChangeAlgorithm(StrEnum):
    """Supported spectral change-screening algorithms."""

    DELTA_NDVI = "delta_ndvi"
    NORMALIZED_NDVI_DIFFERENCE = "normalized_ndvi_difference"


class OutputFormat(StrEnum):
    """Supported pipeline output artifact formats."""

    GEOTIFF = "geotiff"
    GEOJSON = "geojson"
    HTML = "html"


class QAStatus(StrEnum):
    """Outcome status of an individual Geospatial QA check."""

    PASS = "PASS"
    WARNING = "WARNING"
    FAIL = "FAIL"
    SKIPPED = "SKIPPED"


class QASeverity(StrEnum):
    """Severity level of a Geospatial QA check."""

    CRITICAL = "CRITICAL"
    MAJOR = "MAJOR"
    MINOR = "MINOR"
    INFO = "INFO"


class SCLClass(IntEnum):
    """Official ESA Sentinel-2 Level-2A Scene Classification Layer (SCL) codes."""

    NO_DATA = 0
    SATURATED_OR_DEFECTIVE = 1
    DARK_AREA_PIXELS = 2
    CLOUD_SHADOWS = 3
    VEGETATION = 4
    NOT_VEGETATED = 5
    WATER = 6
    UNCLASSIFIED = 7
    CLOUD_MEDIUM_PROBABILITY = 8
    CLOUD_HIGH_PROBABILITY = 9
    THIN_CIRRUS = 10
    SNOW_OR_ICE = 11


class BoundingBox(BaseModel):
    """Axis-aligned 2D bounding box in a well-defined CRS."""

    model_config = ConfigDict(frozen=True)

    min_x: float
    min_y: float
    max_x: float
    max_y: float

    @model_validator(mode="after")
    def _validate_bounds(self) -> BoundingBox:
        if self.max_x <= self.min_x:
            msg = f"Invalid bounding box: max_x ({self.max_x}) must exceed min_x ({self.min_x})."
            raise ValueError(msg)
        if self.max_y <= self.min_y:
            msg = f"Invalid bounding box: max_y ({self.max_y}) must exceed min_y ({self.min_y})."
            raise ValueError(msg)
        return self

    def as_tuple(self) -> tuple[float, float, float, float]:
        """Return bounding box as (min_x, min_y, max_x, max_y)."""
        return (self.min_x, self.min_y, self.max_x, self.max_y)
