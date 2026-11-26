"""Declarative YAML pipeline configuration models with strict scientific validation."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pyproj import CRS
from pyproj.exceptions import CRSError

from eoflow.models.common import ChangeAlgorithm, OutputFormat, ResamplingMethod

DEFAULT_EXCLUDED_SCL_CLASSES: tuple[int, ...] = (0, 1, 3, 8, 9, 10, 11)
SUPPORTED_SENTINEL2_BANDS: frozenset[str] = frozenset(
    {"B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"}
)
REQUIRED_NDVI_BANDS: frozenset[str] = frozenset({"B04", "B08"})


class AOIConfig(BaseModel):
    """Area of Interest (AOI) configuration."""

    model_config = ConfigDict(extra="forbid")

    file: Path = Field(description="Path to the AOI GeoJSON file (WGS84 / EPSG:4326).")
    max_area_km2: float = Field(
        default=250.0,
        gt=0.0,
        le=10000.0,
        description="Upper guardrail on AOI area in square kilometers.",
    )


class SourceConfig(BaseModel):
    """STAC catalog and collection configuration."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(default="copernicus", min_length=1)
    catalog: str = Field(
        default="https://stac.dataspace.copernicus.eu/v1/",
        min_length=1,
    )
    collection: str = Field(default="sentinel-2-l2a", min_length=1)
    max_cloud_cover_pct: float = Field(
        default=20.0,
        ge=0.0,
        le=100.0,
        description="Maximum scene-level cloud cover percentage for discovery/QA checks.",
    )


class AcquisitionRef(BaseModel):
    """Reference to an explicit STAC item acquisition."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(min_length=1, description="Exact STAC Item ID.")

    @field_validator("item_id")
    @classmethod
    def _strip_item_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Acquisition item_id must not be blank.")
        return cleaned


class AcquisitionsConfig(BaseModel):
    """Pair of before/after satellite acquisitions to compare."""

    model_config = ConfigDict(extra="forbid")

    before: AcquisitionRef
    after: AcquisitionRef

    @model_validator(mode="after")
    def _validate_distinct_items(self) -> AcquisitionsConfig:
        if self.before.item_id == self.after.item_id:
            msg = (
                f"Before and after acquisitions must reference distinct STAC items "
                f"(both are '{self.before.item_id}')."
            )
            raise ValueError(msg)
        return self


class CloudMaskingConfig(BaseModel):
    """Sentinel-2 Scene Classification Layer (SCL) cloud and invalid-pixel masking config."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    scl_asset: str = Field(default="SCL_20m", min_length=1)
    excluded_classes: list[int] = Field(
        default_factory=lambda: list(DEFAULT_EXCLUDED_SCL_CLASSES),
        description="SCL integer class values masked out prior to index calculation.",
    )
    exclude_dark_pixels: bool = Field(
        default=False,
        description="Exclude SCL class 2 (dark area / topographic shadow pixels).",
    )
    exclude_unclassified: bool = Field(
        default=False,
        description="Exclude SCL class 7 (unclassified / low-probability cloud pixels).",
    )

    @model_validator(mode="after")
    def _reconcile_scl_classes(self) -> CloudMaskingConfig:
        invalid_codes = [code for code in self.excluded_classes if code < 0 or code > 11]
        if invalid_codes:
            msg = f"Invalid Sentinel-2 SCL class codes {invalid_codes}; valid range is 0..11."
            raise ValueError(msg)

        classes = set(self.excluded_classes)
        if self.exclude_dark_pixels:
            classes.add(2)
        elif 2 in classes:
            self.exclude_dark_pixels = True

        if self.exclude_unclassified:
            classes.add(7)
        elif 7 in classes:
            self.exclude_unclassified = True

        self.excluded_classes = sorted(classes)
        return self


class ProcessingConfig(BaseModel):
    """Raster reprojection, grid alignment, radiometric scaling, and masking parameters."""

    model_config = ConfigDict(extra="forbid")

    target_crs: str = Field(
        default="AUTO_UTM",
        min_length=1,
        description="Projected CRS in meters (e.g. 'EPSG:32630') or 'AUTO_UTM'.",
    )
    target_resolution: float = Field(
        default=10.0,
        gt=0.0,
        le=1000.0,
        description="Target output pixel size in meters.",
    )
    resampling: ResamplingMethod = Field(
        default=ResamplingMethod.BILINEAR,
        description="Resampling method for continuous reflectance bands (SCL always uses nearest).",
    )
    bands: list[str] = Field(
        default_factory=lambda: ["B04", "B08"],
        description="Sentinel-2 bands to ingest and align (must include B04 and B08).",
    )
    radiometric_offset_correction: bool = Field(
        default=True,
        description="Apply Sentinel-2 L2A PB 04.00+ BOA_ADD_OFFSET (-1000) correction.",
    )
    cloud_masking: CloudMaskingConfig = Field(default_factory=CloudMaskingConfig)
    min_valid_pixel_fraction: float = Field(
        default=0.80,
        gt=0.0,
        le=1.0,
        description="Minimum required fraction of unmasked AOI pixels per acquisition.",
    )

    @field_validator("target_crs")
    @classmethod
    def _validate_target_crs(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned.upper() == "AUTO_UTM":
            return "AUTO_UTM"

        try:
            crs = CRS.from_user_input(cleaned)
        except CRSError as exc:
            raise ValueError(f"Invalid CRS definition '{cleaned}': {exc}") from exc
        if not crs.is_projected:
            msg = (
                f"target_crs '{cleaned}' is geographic, not projected. "
                "Because target_resolution is defined in meters, specify a projected CRS "
                "(e.g., 'EPSG:32630') or 'AUTO_UTM'."
            )
            raise ValueError(msg)

        axis_units = {axis.unit_name.lower() for axis in crs.axis_info}
        if not axis_units.issubset({"metre", "meter", "metres", "meters"}):
            msg = f"target_crs '{cleaned}' must use meter units; found {sorted(axis_units)}."
            raise ValueError(msg)

        return cleaned

    @field_validator("bands")
    @classmethod
    def _validate_bands(cls, value: list[str]) -> list[str]:
        normalized: list[str] = []
        for raw_band in value:
            band = raw_band.strip().upper()
            if band not in SUPPORTED_SENTINEL2_BANDS:
                msg = (
                    f"Unsupported Sentinel-2 band '{raw_band}'. "
                    f"Supported bands: {sorted(SUPPORTED_SENTINEL2_BANDS)}."
                )
                raise ValueError(msg)
            if band not in normalized:
                normalized.append(band)

        missing_required = REQUIRED_NDVI_BANDS - set(normalized)
        if missing_required:
            msg = (
                f"Bands configuration must include {sorted(REQUIRED_NDVI_BANDS)} for NDVI "
                f"(missing: {sorted(missing_required)})."
            )
            raise ValueError(msg)

        return normalized


class AnalysisConfig(BaseModel):
    """Spectral change-screening algorithm and sensitivity parameters."""

    model_config = ConfigDict(extra="forbid")

    algorithm: ChangeAlgorithm = Field(default=ChangeAlgorithm.DELTA_NDVI)
    threshold: float = Field(
        default=0.15,
        gt=0.0,
        le=2.0,
        description="Primary absolute change threshold |delta_ndvi| >= threshold.",
    )
    sensitivity_thresholds: list[float] = Field(
        default_factory=lambda: [0.10, 0.15, 0.20, 0.25, 0.30],
        description="Thresholds evaluated in the sensitivity analysis table.",
    )
    min_change_area_m2: float = Field(
        default=100.0,
        ge=0.0,
        description="Minimum contiguous candidate polygon area in square meters.",
    )
    normalized_diff_epsilon: float = Field(
        default=0.05,
        gt=0.0,
        le=1.0,
        description="Minimum |NDVI_after + NDVI_before| guard for experimental normalized diff.",
    )

    @field_validator("sensitivity_thresholds")
    @classmethod
    def _validate_sensitivity_thresholds(cls, value: list[float]) -> list[float]:
        if not value:
            raise ValueError("sensitivity_thresholds must contain at least one threshold value.")
        for item in value:
            if item <= 0.0 or item > 2.0:
                msg = f"Sensitivity threshold {item} must lie in (0.0, 2.0]."
                raise ValueError(msg)
        return sorted({round(float(item), 6) for item in value})


class QualityConfig(BaseModel):
    """Geospatial QA execution policy and comparability warning thresholds."""

    model_config = ConfigDict(extra="forbid")

    fail_on_critical: bool = True
    min_aoi_coverage_fraction: float = Field(default=0.95, gt=0.0, le=1.0)
    max_temporal_gap_days: int = Field(default=365, ge=1)
    warn_seasonal_doy_diff_days: int = Field(default=45, ge=1, le=183)


class OutputsConfig(BaseModel):
    """Output directory and artifact generation settings."""

    model_config = ConfigDict(extra="forbid")

    directory: Path = Field(default=Path("output"))
    formats: list[OutputFormat] = Field(
        default_factory=lambda: [
            OutputFormat.GEOTIFF,
            OutputFormat.GEOJSON,
            OutputFormat.HTML,
        ]
    )
    provenance: bool = True

    @field_validator("formats")
    @classmethod
    def _validate_formats(cls, value: list[OutputFormat]) -> list[OutputFormat]:
        if not value:
            raise ValueError("outputs.formats must include at least one output format.")
        deduped: list[OutputFormat] = []
        for fmt in value:
            if fmt not in deduped:
                deduped.append(fmt)
        return deduped


class PipelineConfig(BaseModel):
    """Top-level declarative EOFlow pipeline specification."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, description="Human-readable pipeline run identifier.")
    description: str = Field(default="", description="Optional analytical context or notes.")
    aoi: AOIConfig
    source: SourceConfig = Field(default_factory=SourceConfig)
    acquisitions: AcquisitionsConfig
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    outputs: OutputsConfig = Field(default_factory=OutputsConfig)

    def resolve_aoi_path(self, config_path: Path | None = None) -> Path:
        """Resolve AOI file path against current working directory or config parent directory."""
        if self.aoi.file.is_absolute() or self.aoi.file.exists():
            return self.aoi.file
        if config_path is not None:
            candidate = config_path.parent / self.aoi.file
            if candidate.exists():
                return candidate
        return self.aoi.file
