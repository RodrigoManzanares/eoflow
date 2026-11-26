"""Raster grid alignment, L2A radiometric scaling, resampling, and SCL cloud masking."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import rasterio
from affine import Affine
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, reproject

from eoflow.exceptions import ProcessingError
from eoflow.ingestion.models import IngestedAcquisition, IngestedPair
from eoflow.models.common import BoundingBox, ResamplingMethod, SCLClass
from eoflow.models.config import ProcessingConfig
from eoflow.processing.aoi import AOIContext

S2_QUANTIFICATION_VALUE = 10_000.0
S2_PB04_ADD_OFFSET = -1_000.0
S2_PB04_MIN_BASELINE = 4.0

_RESAMPLING_MAP: dict[ResamplingMethod, Resampling] = {
    ResamplingMethod.NEAREST: Resampling.nearest,
    ResamplingMethod.BILINEAR: Resampling.bilinear,
    ResamplingMethod.CUBIC: Resampling.cubic,
}


@dataclass(frozen=True)
class ReferenceGrid:
    """Target spatial grid specification shared across all aligned rasters in a run."""

    crs: str
    resolution_m: float
    width: int
    height: int
    transform: Affine
    bounds: BoundingBox


@dataclass(frozen=True)
class AcquisitionMaskStats:
    """Pixel accounting and SCL class distribution inside the AOI for one acquisition."""

    aoi_total_pixels: int
    valid_pixels: int
    excluded_pixels: int
    valid_fraction: float
    excluded_fraction: float
    scl_class_pixel_counts: dict[str, int]


@dataclass
class AlignedAcquisition:
    """Aligned, radiometrically calibrated, and cloud-masked raster stack for one date."""

    item_id: str
    datetime_utc_iso: str
    processing_baseline: str | None
    radiometric_offset_applied: float
    grid: ReferenceGrid
    bands: dict[str, npt.NDArray[np.float32]]
    scl: npt.NDArray[np.uint8] | None
    valid_mask: npt.NDArray[np.bool_]
    mask_stats: AcquisitionMaskStats


@dataclass
class PreprocessedPair:
    """Grid-aligned, masked before/after pair ready for spectral change screening."""

    grid: ReferenceGrid
    aoi_mask: npt.NDArray[np.bool_]
    before: AlignedAcquisition
    after: AlignedAcquisition
    joint_valid_mask: npt.NDArray[np.bool_]
    joint_valid_pixels: int
    joint_valid_fraction: float
    resampling_reflectance: ResamplingMethod
    resampling_scl: ResamplingMethod = ResamplingMethod.NEAREST


def build_reference_grid(aoi: AOIContext, resolution_m: float) -> ReferenceGrid:
    """Construct a snapped, north-up reference grid covering the projected AOI."""
    if resolution_m <= 0.0:
        raise ProcessingError(f"Target resolution must be positive; got {resolution_m}.")

    min_x = math.floor(aoi.bbox_projected.min_x / resolution_m) * resolution_m
    min_y = math.floor(aoi.bbox_projected.min_y / resolution_m) * resolution_m
    max_x = math.ceil(aoi.bbox_projected.max_x / resolution_m) * resolution_m
    max_y = math.ceil(aoi.bbox_projected.max_y / resolution_m) * resolution_m

    width = max(1, int(round((max_x - min_x) / resolution_m)))
    height = max(1, int(round((max_y - min_y) / resolution_m)))

    snapped_max_x = min_x + width * resolution_m
    snapped_min_y = max_y - height * resolution_m

    transform = Affine(resolution_m, 0.0, min_x, 0.0, -resolution_m, max_y)
    return ReferenceGrid(
        crs=aoi.target_crs,
        resolution_m=resolution_m,
        width=width,
        height=height,
        transform=transform,
        bounds=BoundingBox(
            min_x=min_x,
            min_y=snapped_min_y,
            max_x=snapped_max_x,
            max_y=max_y,
        ),
    )


def build_aoi_raster_mask(aoi: AOIContext, grid: ReferenceGrid) -> npt.NDArray[np.bool_]:
    """Rasterize the projected AOI polygon onto the reference grid (True = inside AOI)."""
    inside_mask = geometry_mask(
        geometries=[aoi.geometry_projected],
        out_shape=(grid.height, grid.width),
        transform=grid.transform,
        invert=True,
        all_touched=False,
    )
    if not np.any(inside_mask):
        # Fallback for micro-AOIs smaller than one pixel center spacing
        inside_mask = geometry_mask(
            geometries=[aoi.geometry_projected],
            out_shape=(grid.height, grid.width),
            transform=grid.transform,
            invert=True,
            all_touched=True,
        )
    return np.asarray(inside_mask, dtype=np.bool_)


def _parse_baseline_float(baseline: str | None) -> float | None:
    """Parse Sentinel-2 processing baseline string (e.g. '05.11' or 'N0511') to float."""
    if not baseline:
        return None
    cleaned = baseline.strip().upper().lstrip("N")
    try:
        if "." in cleaned:
            return float(cleaned)
        if len(cleaned) == 4 and cleaned.isdigit():
            return float(f"{cleaned[:2]}.{cleaned[2:]}")
        return float(cleaned)
    except ValueError:
        return None


def resolve_radiometric_offset(
    processing_baseline: str | None,
    offset_correction_enabled: bool,
) -> float:
    """Return the BOA radiometric offset in DN units (-1000.0 for PB >= 04.00, else 0.0)."""
    if not offset_correction_enabled:
        return 0.0
    baseline_val = _parse_baseline_float(processing_baseline)
    if baseline_val is None or baseline_val >= S2_PB04_MIN_BASELINE:
        return S2_PB04_ADD_OFFSET
    return 0.0


def _warp_reflectance_band(
    raster_path: Path,
    grid: ReferenceGrid,
    resampling_method: ResamplingMethod,
    boa_offset_dn: float,
) -> npt.NDArray[np.float32]:
    """Calibrate a Sentinel-2 L2A band to surface reflectance and warp to the reference grid."""
    try:
        with rasterio.open(raster_path) as src:
            if src.crs is None:
                raise ProcessingError(f"Source raster '{raster_path}' is missing CRS metadata.")
            raw = src.read(1).astype(np.float32)
            src_nodata = src.nodata

            invalid = ~np.isfinite(raw)
            if src_nodata is not None:
                invalid |= np.isclose(raw, float(src_nodata))
            else:
                # Sentinel-2 L2A reserves DN == 0 for NoData
                invalid |= raw == 0.0

            reflectance_src = (raw + boa_offset_dn) / S2_QUANTIFICATION_VALUE
            reflectance_src[invalid] = np.nan

            dst = np.full((grid.height, grid.width), np.nan, dtype=np.float32)
            reproject(
                source=reflectance_src,
                destination=dst,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=np.nan,
                dst_transform=grid.transform,
                dst_crs=grid.crs,
                dst_nodata=np.nan,
                resampling=_RESAMPLING_MAP[resampling_method],
            )
            return dst
    except ProcessingError:
        raise
    except Exception as exc:
        raise ProcessingError(
            f"Failed to reproject reflectance band '{raster_path}' to {grid.crs}: {exc}"
        ) from exc


def _warp_scl_layer(raster_path: Path, grid: ReferenceGrid) -> npt.NDArray[np.uint8]:
    """Warp categorical Sentinel-2 SCL layer strictly using nearest-neighbor resampling."""
    try:
        with rasterio.open(raster_path) as src:
            if src.crs is None:
                raise ProcessingError(f"SCL raster '{raster_path}' is missing CRS metadata.")
            raw_scl = src.read(1).astype(np.uint8)
            dst_scl = np.zeros((grid.height, grid.width), dtype=np.uint8)
            reproject(
                source=raw_scl,
                destination=dst_scl,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=0,
                dst_transform=grid.transform,
                dst_crs=grid.crs,
                dst_nodata=0,
                resampling=Resampling.nearest,
            )
            return dst_scl
    except ProcessingError:
        raise
    except Exception as exc:
        raise ProcessingError(
            f"Failed to reproject categorical SCL layer '{raster_path}' to {grid.crs}: {exc}"
        ) from exc


def _summarize_scl_counts(
    scl: npt.NDArray[np.uint8] | None,
    aoi_mask: npt.NDArray[np.bool_],
) -> dict[str, int]:
    """Count pixels per Sentinel-2 SCL class inside the AOI."""
    if scl is None:
        return {}
    aoi_scl = scl[aoi_mask]
    counts: dict[str, int] = {}
    for scl_member in SCLClass:
        count = int(np.count_nonzero(aoi_scl == int(scl_member.value)))
        if count > 0:
            label = f"{scl_member.value}_{scl_member.name.lower()}"
            counts[label] = count
    return counts


def preprocess_acquisition(
    acquisition: IngestedAcquisition,
    grid: ReferenceGrid,
    aoi_mask: npt.NDArray[np.bool_],
    config: ProcessingConfig,
) -> AlignedAcquisition:
    """Align all configured bands and SCL mask for a single acquisition onto the reference grid."""
    missing = [band for band in config.bands if band not in acquisition.assets]
    if missing:
        raise ProcessingError(
            f"Acquisition '{acquisition.item_id}' is missing required ingested bands {missing}."
        )

    boa_offset = resolve_radiometric_offset(
        processing_baseline=acquisition.processing_baseline,
        offset_correction_enabled=config.radiometric_offset_correction,
    )

    aligned_bands: dict[str, npt.NDArray[np.float32]] = {}
    finite_bands_mask = np.ones((grid.height, grid.width), dtype=np.bool_)

    for band in config.bands:
        band_arr = _warp_reflectance_band(
            raster_path=acquisition.assets[band].local_path,
            grid=grid,
            resampling_method=config.resampling,
            boa_offset_dn=boa_offset,
        )
        aligned_bands[band] = band_arr
        finite_bands_mask &= np.isfinite(band_arr)

    scl_arr: npt.NDArray[np.uint8] | None = None
    scl_clear_mask = np.ones((grid.height, grid.width), dtype=np.bool_)

    if config.cloud_masking.enabled:
        scl_key = config.cloud_masking.scl_asset
        if scl_key not in acquisition.assets:
            raise ProcessingError(
                f"Cloud masking is enabled, but acquisition '{acquisition.item_id}' "
                f"does not have ingested asset '{scl_key}'."
            )
        scl_arr = _warp_scl_layer(acquisition.assets[scl_key].local_path, grid=grid)
        excluded_arr = np.asarray(config.cloud_masking.excluded_classes, dtype=np.uint8)
        scl_clear_mask = ~np.isin(scl_arr, excluded_arr) & (scl_arr <= 11)

    valid_mask = aoi_mask & finite_bands_mask & scl_clear_mask

    # Enforce masking on every band array so masked pixels are never used downstream
    for band_arr in aligned_bands.values():
        band_arr[~valid_mask] = np.nan

    aoi_total_pixels = int(np.count_nonzero(aoi_mask))
    if aoi_total_pixels == 0:
        raise ProcessingError("AOI contains zero raster pixels on the configured reference grid.")

    valid_pixels = int(np.count_nonzero(valid_mask))
    excluded_pixels = aoi_total_pixels - valid_pixels
    valid_fraction = valid_pixels / aoi_total_pixels
    excluded_fraction = excluded_pixels / aoi_total_pixels

    stats = AcquisitionMaskStats(
        aoi_total_pixels=aoi_total_pixels,
        valid_pixels=valid_pixels,
        excluded_pixels=excluded_pixels,
        valid_fraction=valid_fraction,
        excluded_fraction=excluded_fraction,
        scl_class_pixel_counts=_summarize_scl_counts(scl_arr, aoi_mask),
    )

    return AlignedAcquisition(
        item_id=acquisition.item_id,
        datetime_utc_iso=acquisition.datetime_utc.isoformat(),
        processing_baseline=acquisition.processing_baseline,
        radiometric_offset_applied=boa_offset,
        grid=grid,
        bands=aligned_bands,
        scl=scl_arr,
        valid_mask=valid_mask,
        mask_stats=stats,
    )


def validate_grid_compatibility(before: AlignedAcquisition, after: AlignedAcquisition) -> None:
    """Verify that before and after acquisitions share identical CRS, transform, and dimensions."""
    if before.grid != after.grid:
        raise ProcessingError(
            f"Preprocessed grids are incompatible between '{before.item_id}' and "
            f"'{after.item_id}': {before.grid} != {after.grid}."
        )

    expected_shape = (before.grid.height, before.grid.width)
    for label, acq in (("before", before), ("after", after)):
        for band, arr in acq.bands.items():
            if arr.shape != expected_shape:
                raise ProcessingError(
                    f"Band '{band}' in '{label}' ({acq.item_id}) has shape {arr.shape}, "
                    f"expected {expected_shape}."
                )
        if acq.valid_mask.shape != expected_shape:
            raise ProcessingError(
                f"Valid mask in '{label}' ({acq.item_id}) has shape {acq.valid_mask.shape}, "
                f"expected {expected_shape}."
            )


def preprocess_pair(
    ingested: IngestedPair,
    aoi: AOIContext,
    config: ProcessingConfig,
) -> PreprocessedPair:
    """Align, radiometrically calibrate, and cloud-mask an ingested before/after pair."""
    grid = build_reference_grid(aoi=aoi, resolution_m=config.target_resolution)
    aoi_mask = build_aoi_raster_mask(aoi=aoi, grid=grid)

    before_aligned = preprocess_acquisition(
        acquisition=ingested.before,
        grid=grid,
        aoi_mask=aoi_mask,
        config=config,
    )
    after_aligned = preprocess_acquisition(
        acquisition=ingested.after,
        grid=grid,
        aoi_mask=aoi_mask,
        config=config,
    )

    validate_grid_compatibility(before_aligned, after_aligned)

    joint_valid_mask = before_aligned.valid_mask & after_aligned.valid_mask
    aoi_total_pixels = int(np.count_nonzero(aoi_mask))
    joint_valid_pixels = int(np.count_nonzero(joint_valid_mask))
    joint_valid_fraction = joint_valid_pixels / aoi_total_pixels

    return PreprocessedPair(
        grid=grid,
        aoi_mask=aoi_mask,
        before=before_aligned,
        after=after_aligned,
        joint_valid_mask=joint_valid_mask,
        joint_valid_pixels=joint_valid_pixels,
        joint_valid_fraction=joint_valid_fraction,
        resampling_reflectance=config.resampling,
    )
