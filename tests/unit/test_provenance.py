"""Unit tests for versioned provenance manifest generation and run lookup."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from eoflow.analysis.screening import export_change_outputs, run_change_screening
from eoflow.config.loader import load_pipeline_config
from eoflow.exceptions import EOFlowError
from eoflow.ingestion.downloader import ingest_pair
from eoflow.ingestion.fixtures import generate_synthetic_sentinel2_pair
from eoflow.models.common import OutputFormat
from eoflow.processing.aoi import load_and_validate_aoi
from eoflow.processing.raster import preprocess_pair
from eoflow.provenance.manifest import (
    build_provenance_manifest,
    find_manifest_by_run_id,
    generate_run_id,
    write_provenance_manifest,
)
from eoflow.provenance.models import PROVENANCE_SCHEMA_VERSION, ExecutionStatus
from eoflow.quality.checks import run_geospatial_qa


def test_generate_run_id_is_unique_and_filesystem_safe() -> None:
    ts = datetime(2025, 7, 20, 12, 30, 0, tzinfo=UTC)
    id1 = generate_run_id("Aranjuez NDVI Screening!", started_at=ts)
    id2 = generate_run_id("Aranjuez NDVI Screening!", started_at=ts)

    assert id1.startswith("20250720T123000Z-aranjuez-ndvi-screening-")
    assert id1 != id2


def test_build_write_and_inspect_provenance_manifest(tmp_path: Path) -> None:
    cfg = load_pipeline_config(Path("examples/configs/sentinel-change.yaml"))
    aoi = load_and_validate_aoi(cfg.resolve_aoi_path(), target_crs=cfg.processing.target_crs)

    started_at = datetime(2025, 7, 20, 14, 0, 0, tzinfo=UTC)
    run_id = generate_run_id(cfg.name, started_at=started_at)
    run_dir = tmp_path / "output" / run_id

    pair = generate_synthetic_sentinel2_pair(tmp_path / "fixtures", aoi)
    ingested = ingest_pair(pair=pair, aoi=aoi, cache_dir=tmp_path / "cache")
    preprocessed = preprocess_pair(ingested=ingested, aoi=aoi, config=cfg.processing)
    screening = run_change_screening(
        ingested=ingested,
        preprocessed=preprocessed,
        aoi=aoi,
        analysis_config=cfg.analysis,
        quality_config=cfg.quality,
    )
    exported = export_change_outputs(
        result=screening,
        grid=preprocessed.grid,
        output_dir=run_dir,
        formats=[OutputFormat.GEOTIFF, OutputFormat.GEOJSON],
    )
    qa_report = run_geospatial_qa(
        config=cfg,
        aoi=aoi,
        ingested=ingested,
        preprocessed=preprocessed,
        screening=screening,
    )

    completed_at = started_at + timedelta(seconds=2.5)
    manifest = build_provenance_manifest(
        run_id=run_id,
        execution_mode="offline-fixture",
        started_at=started_at,
        completed_at=completed_at,
        execution_status=ExecutionStatus.SUCCESS,
        config=cfg,
        aoi=aoi,
        ingested=ingested,
        preprocessed=preprocessed,
        screening=screening,
        qa_report=qa_report,
        exported_files=exported,
    )

    manifest_path = write_provenance_manifest(manifest, run_dir)
    assert manifest_path.is_file()

    loaded = find_manifest_by_run_id(tmp_path / "output", run_id)
    assert loaded.schema_version == PROVENANCE_SCHEMA_VERSION
    assert loaded.run_id == run_id
    assert loaded.execution_status == ExecutionStatus.SUCCESS
    assert loaded.duration_seconds == pytest.approx(2.5)
    assert len(loaded.aoi.sha256) == 64
    assert len(loaded.acquisitions) == 2
    assert loaded.acquisitions[0].role == "before"
    assert loaded.acquisitions[1].role == "after"
    assert "gdal" in loaded.environment.libraries
    assert "proj" in loaded.environment.libraries
    assert loaded.qa_report is not None
    assert loaded.qa_report.total_checks == 15
    assert len(loaded.outputs) == len(exported)
    assert all(len(item.sha256) == 64 for item in loaded.outputs)


def test_find_manifest_by_run_id_raises_when_missing(tmp_path: Path) -> None:
    with pytest.raises(EOFlowError, match="No provenance manifest found"):
        find_manifest_by_run_id(tmp_path, "nonexistent-run-id")
