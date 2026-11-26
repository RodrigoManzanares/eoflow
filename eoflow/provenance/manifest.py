"""Provenance manifest builder, serializer, and run-ID lookup utilities."""

from __future__ import annotations

import json
import platform
import re
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jinja2
import matplotlib
import numpy
import pydantic
import pyproj
import pystac
import pystac_client
import rasterio
import shapely
from pydantic import ValidationError

from eoflow import __version__
from eoflow.analysis.models import ChangeScreeningResult
from eoflow.exceptions import EOFlowError
from eoflow.ingestion.downloader import compute_sha256
from eoflow.ingestion.models import IngestedAcquisition, IngestedPair
from eoflow.models.config import PipelineConfig
from eoflow.processing.aoi import AOIContext
from eoflow.processing.raster import AlignedAcquisition, PreprocessedPair
from eoflow.provenance.models import (
    AcquisitionProvenanceRecord,
    AOIProvenanceRecord,
    ArtifactRecord,
    EnvironmentMetadata,
    ExecutionStatus,
    ProvenanceManifest,
)
from eoflow.quality.models import QAReport

MANIFEST_FILENAME = "provenance_manifest.json"


def generate_run_id(pipeline_name: str, started_at: datetime | None = None) -> str:
    """Create a sortable, collision-resistant unique run identifier."""
    ts = (started_at or datetime.now(UTC)).astimezone(UTC)
    stamp = ts.strftime("%Y%m%dT%H%M%SZ")
    slug = re.sub(r"[^a-z0-9]+", "-", pipeline_name.lower()).strip("-") or "run"
    short_uid = uuid.uuid4().hex[:6]
    return f"{stamp}-{slug[:32]}-{short_uid}"


def collect_environment_metadata() -> EnvironmentMetadata:
    """Capture Python runtime and native geospatial library versions."""
    libraries = {
        "rasterio": rasterio.__version__,
        "gdal": rasterio.__gdal_version__,
        "pyproj": pyproj.__version__,
        "proj": pyproj.proj_version_str,
        "shapely": shapely.__version__,
        "geos": shapely.geos_version_string,
        "numpy": numpy.__version__,
        "pydantic": pydantic.__version__,
        "pystac": pystac.__version__,
        "pystac_client": pystac_client.__version__,
        "matplotlib": matplotlib.__version__,
        "jinja2": jinja2.__version__,
    }
    return EnvironmentMetadata(
        eoflow_version=__version__,
        python_version=sys.version.split()[0],
        platform=f"{platform.system()} {platform.machine()}",
        libraries=libraries,
    )


def _build_acquisition_record(
    role: str,
    ingested_acq: IngestedAcquisition,
    aligned_acq: AlignedAcquisition | None,
) -> AcquisitionProvenanceRecord:
    """Build provenance record for one acquisition and its selected assets."""
    assets_meta: dict[str, dict[str, Any]] = {}
    for logical_name, asset in ingested_acq.assets.items():
        assets_meta[logical_name] = {
            "asset_key": asset.asset_key,
            "source_href": asset.source_href,
            "local_path": str(asset.local_path),
            "sha256": asset.sha256,
            "size_bytes": asset.size_bytes,
            "from_cache": asset.from_cache,
            "clipped_to_aoi_buffer": asset.clipped_to_aoi_buffer,
            "native_crs": asset.native_crs,
            "native_resolution_m": list(asset.native_resolution_m),
        }

    return AcquisitionProvenanceRecord(
        role=role,
        item_id=ingested_acq.item_id,
        collection=ingested_acq.collection,
        datetime_utc=ingested_acq.datetime_utc.isoformat(),
        platform=ingested_acq.platform,
        mgrs_tile=ingested_acq.mgrs_tile,
        processing_baseline=ingested_acq.processing_baseline,
        radiometric_offset_applied=(
            aligned_acq.radiometric_offset_applied if aligned_acq is not None else None
        ),
        cloud_cover_pct=ingested_acq.cloud_cover_pct,
        aoi_coverage_fraction=ingested_acq.aoi_coverage_fraction,
        valid_pixel_fraction=(
            aligned_acq.mask_stats.valid_fraction if aligned_acq is not None else None
        ),
        selected_assets=assets_meta,
    )


def _collect_artifact_records(exported_files: dict[str, Path]) -> list[ArtifactRecord]:
    """Compute file sizes and SHA-256 checksums for all exported output files."""
    records: list[ArtifactRecord] = []
    for name, path in sorted(exported_files.items()):
        if path.is_file():
            records.append(
                ArtifactRecord(
                    name=name,
                    path=str(path),
                    sha256=compute_sha256(path),
                    size_bytes=path.stat().st_size,
                )
            )
    return records


def build_provenance_manifest(
    run_id: str,
    execution_mode: str,
    started_at: datetime,
    completed_at: datetime,
    execution_status: ExecutionStatus,
    config: PipelineConfig,
    aoi: AOIContext,
    ingested: IngestedPair | None = None,
    preprocessed: PreprocessedPair | None = None,
    screening: ChangeScreeningResult | None = None,
    qa_report: QAReport | None = None,
    exported_files: dict[str, Path] | None = None,
    errors: list[str] | None = None,
) -> ProvenanceManifest:
    """Assemble a complete versioned ProvenanceManifest for a pipeline execution."""
    start_utc = started_at.astimezone(UTC)
    end_utc = completed_at.astimezone(UTC)
    duration_s = max(0.0, (end_utc - start_utc).total_seconds())

    aoi_sha256 = compute_sha256(aoi.source_path) if aoi.source_path.is_file() else "unavailable"
    aoi_record = AOIProvenanceRecord(
        file_path=str(aoi.source_path),
        sha256=aoi_sha256,
        target_crs=aoi.target_crs,
        area_m2=round(aoi.area_m2, 4),
        area_hectares=round(aoi.area_hectares, 6),
        bbox_wgs84=aoi.bbox_wgs84.as_tuple(),
        bbox_projected=aoi.bbox_projected.as_tuple(),
    )

    acquisition_records: list[AcquisitionProvenanceRecord] = []
    if ingested is not None:
        acquisition_records.append(
            _build_acquisition_record(
                role="before",
                ingested_acq=ingested.before,
                aligned_acq=preprocessed.before if preprocessed is not None else None,
            )
        )
        acquisition_records.append(
            _build_acquisition_record(
                role="after",
                ingested_acq=ingested.after,
                aligned_acq=preprocessed.after if preprocessed is not None else None,
            )
        )

    processing_summary: dict[str, Any] = {
        "target_crs": aoi.target_crs,
        "target_resolution_m": config.processing.target_resolution,
        "resampling_reflectance": config.processing.resampling.value,
        "resampling_scl": "nearest",
        "bands": list(config.processing.bands),
        "radiometric_offset_correction": config.processing.radiometric_offset_correction,
        "cloud_masking": config.processing.cloud_masking.model_dump(mode="json"),
        "min_valid_pixel_fraction": config.processing.min_valid_pixel_fraction,
    }
    if preprocessed is not None:
        processing_summary.update(
            {
                "grid_width_px": preprocessed.grid.width,
                "grid_height_px": preprocessed.grid.height,
                "grid_bounds": list(preprocessed.grid.bounds.as_tuple()),
                "before_valid_fraction": round(preprocessed.before.mask_stats.valid_fraction, 6),
                "after_valid_fraction": round(preprocessed.after.mask_stats.valid_fraction, 6),
                "joint_valid_fraction": round(preprocessed.joint_valid_fraction, 6),
                "joint_valid_pixels": preprocessed.joint_valid_pixels,
            }
        )

    analysis_summary: dict[str, Any] = {
        "algorithm": config.analysis.algorithm.value,
        "primary_threshold": config.analysis.threshold,
        "sensitivity_thresholds": list(config.analysis.sensitivity_thresholds),
        "min_change_area_m2": config.analysis.min_change_area_m2,
    }
    if screening is not None:
        analysis_summary["metrics"] = screening.summary.model_dump(mode="json")
        analysis_summary["comparability"] = screening.comparability.model_dump(mode="json")
        analysis_summary["sensitivity"] = [
            row.model_dump(mode="json") for row in screening.sensitivity
        ]

    aggregated_warnings: list[str] = []
    if screening is not None:
        aggregated_warnings.extend(screening.comparability.warnings)
    if qa_report is not None:
        for check in qa_report.checks:
            if check.status.value == "WARNING":
                msg = f"[{check.check_id}] {check.explanation}"
                if msg not in aggregated_warnings:
                    aggregated_warnings.append(msg)

    return ProvenanceManifest(
        run_id=run_id,
        execution_mode=execution_mode,
        started_at_utc=start_utc.isoformat(),
        completed_at_utc=end_utc.isoformat(),
        duration_seconds=round(duration_s, 4),
        execution_status=execution_status,
        pipeline_name=config.name,
        pipeline_description=config.description,
        pipeline_config=config.model_dump(mode="json"),
        source_catalog={
            "provider": config.source.provider,
            "catalog": config.source.catalog,
            "collection": config.source.collection,
        },
        aoi=aoi_record,
        acquisitions=acquisition_records,
        processing_summary=processing_summary,
        analysis_summary=analysis_summary,
        qa_report=qa_report,
        environment=collect_environment_metadata(),
        outputs=_collect_artifact_records(exported_files or {}),
        warnings=aggregated_warnings,
        errors=list(errors or []),
    )


def write_provenance_manifest(manifest: ProvenanceManifest, output_dir: Path) -> Path:
    """Serialize a ProvenanceManifest to provenance_manifest.json inside output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / MANIFEST_FILENAME
    payload = manifest.model_dump(mode="json")
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return manifest_path


def load_provenance_manifest(manifest_path: Path) -> ProvenanceManifest:
    """Load and validate a ProvenanceManifest from a JSON file."""
    if not manifest_path.is_file():
        raise EOFlowError(f"Provenance manifest not found: {manifest_path}")
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        return ProvenanceManifest.model_validate(raw)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        raise EOFlowError(f"Failed to parse provenance manifest '{manifest_path}': {exc}") from exc


def find_manifest_by_run_id(base_output_dir: Path, run_id: str) -> ProvenanceManifest:
    """Locate and load a provenance manifest by run ID under base_output_dir."""
    direct_candidate = base_output_dir / run_id / MANIFEST_FILENAME
    if direct_candidate.is_file():
        return load_provenance_manifest(direct_candidate)

    if base_output_dir.is_dir():
        for candidate in sorted(base_output_dir.rglob(MANIFEST_FILENAME)):
            manifest = load_provenance_manifest(candidate)
            if manifest.run_id == run_id:
                return manifest

    raise EOFlowError(
        f"No provenance manifest found for run ID '{run_id}' under '{base_output_dir}'."
    )
