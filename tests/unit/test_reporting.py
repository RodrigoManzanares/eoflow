"""Unit tests for self-contained HTML report generation and embedded candidate evidence."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from eoflow.analysis.screening import export_change_outputs, run_change_screening
from eoflow.config.loader import load_pipeline_config
from eoflow.ingestion.downloader import ingest_pair
from eoflow.ingestion.fixtures import generate_synthetic_sentinel2_pair
from eoflow.models.common import OutputFormat
from eoflow.processing.aoi import load_and_validate_aoi
from eoflow.processing.raster import preprocess_pair
from eoflow.provenance.manifest import build_provenance_manifest, generate_run_id
from eoflow.provenance.models import ExecutionStatus
from eoflow.quality.checks import run_geospatial_qa
from eoflow.reporting.html_report import generate_html_report


def test_generate_self_contained_html_report(tmp_path: Path) -> None:
    cfg = load_pipeline_config(Path("examples/configs/sentinel-change.yaml"))
    aoi = load_and_validate_aoi(cfg.resolve_aoi_path(), target_crs=cfg.processing.target_crs)

    started_at = datetime(2025, 7, 22, 10, 0, 0, tzinfo=UTC)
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
    manifest = build_provenance_manifest(
        run_id=run_id,
        execution_mode="offline-fixture",
        started_at=started_at,
        completed_at=started_at + timedelta(seconds=1.2),
        execution_status=ExecutionStatus.SUCCESS,
        config=cfg,
        aoi=aoi,
        ingested=ingested,
        preprocessed=preprocessed,
        screening=screening,
        qa_report=qa_report,
        exported_files=exported,
    )

    report_path = generate_html_report(
        output_dir=run_dir,
        config=cfg,
        aoi=aoi,
        ingested=ingested,
        preprocessed=preprocessed,
        screening=screening,
        qa_report=qa_report,
        manifest=manifest,
    )

    assert report_path.is_file()
    html = report_path.read_text(encoding="utf-8")

    # Verify self-contained structure (embedded PNG data URIs, no external script/stylesheet tags)
    assert "data:image/png;base64," in html
    assert "<script src=" not in html
    assert '<link rel="stylesheet" href="http' not in html

    # Verify all required analytical sections and candidate evidence cards are rendered
    assert run_id in html
    assert "1. Executive Summary" in html
    assert "2. Area of Interest (AOI) Geographic Overview" in html
    assert "3. Satellite Acquisition Metadata &amp; Comparability Assessment" in html
    assert "4. Before/After Spatial Comparison &amp; Spectral Change Maps" in html
    assert "5. Candidate-Change Statistics &amp; Threshold Sensitivity" in html
    assert "6. Geospatial Quality Assurance (QA) Results" in html
    assert "7. Processing Configuration" in html
    assert "8. Data Provenance &amp; Execution Traceability" in html
    assert "9. Scientific Limitations &amp; Analyst Verification Notes" in html
    assert "CAND-001" in html
    assert "CAND-002" in html
    assert "Spectral change candidate" in html
    assert "QA-IN-001" in html
