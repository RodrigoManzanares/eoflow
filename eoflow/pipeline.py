"""End-to-end orchestrator connecting discovery, ingestion, processing, QA, and reporting."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from eoflow.analysis.models import ChangeScreeningResult
from eoflow.analysis.screening import export_change_outputs, run_change_screening
from eoflow.config.loader import load_pipeline_config
from eoflow.discovery.stac import StacCatalogProtocol, resolve_configured_pair
from eoflow.exceptions import EOFlowError, QualityCheckError
from eoflow.ingestion.downloader import ingest_pair
from eoflow.ingestion.fixtures import generate_synthetic_sentinel2_pair
from eoflow.ingestion.models import IngestedPair
from eoflow.models.common import OutputFormat
from eoflow.models.config import PipelineConfig
from eoflow.processing.aoi import AOIContext, load_and_validate_aoi
from eoflow.processing.raster import PreprocessedPair, preprocess_pair
from eoflow.provenance.manifest import (
    build_provenance_manifest,
    generate_run_id,
    write_provenance_manifest,
)
from eoflow.provenance.models import ExecutionStatus, ProvenanceManifest
from eoflow.quality.checks import enforce_qa_gate, evaluate_geospatial_qa
from eoflow.quality.models import QAReport
from eoflow.reporting.html_report import generate_html_report

ProgressCallback = Callable[[str], None]


@dataclass(frozen=True)
class PipelineRunResult:
    """Artifacts and domain outputs produced by a completed EOFlow pipeline execution."""

    run_id: str
    run_dir: Path
    execution_mode: str
    config: PipelineConfig
    aoi: AOIContext
    ingested: IngestedPair
    preprocessed: PreprocessedPair
    screening: ChangeScreeningResult
    qa_report: QAReport
    manifest: ProvenanceManifest
    manifest_path: Path | None
    report_path: Path | None
    exported_files: dict[str, Path]


def _notify(callback: ProgressCallback | None, message: str) -> None:
    if callback is not None:
        callback(message)


def execute_pipeline(
    config_path: Path,
    *,
    offline: bool = False,
    output_dir_override: Path | None = None,
    cache_dir: Path | None = None,
    force_download: bool = False,
    stac_client: StacCatalogProtocol | None = None,
    progress_callback: ProgressCallback | None = None,
) -> PipelineRunResult:
    """Execute the full EOFlow pipeline and emit validated outputs, provenance, and HTML report."""
    started_at = datetime.now(UTC)

    _notify(progress_callback, f"[1/7] Validating configuration '{config_path}' and AOI...")
    config = load_pipeline_config(config_path)
    aoi_path = config.resolve_aoi_path(config_path)
    aoi = load_and_validate_aoi(
        aoi_path=aoi_path,
        target_crs=config.processing.target_crs,
        max_area_km2=config.aoi.max_area_km2,
    )

    execution_mode = "offline-fixture" if offline else "online"
    run_id = generate_run_id(config.name, started_at=started_at)
    base_output_dir = output_dir_override or config.outputs.directory
    run_dir = base_output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    resolved_cache_dir = cache_dir or (base_output_dir / "_cache")

    ingested: IngestedPair | None = None
    preprocessed: PreprocessedPair | None = None
    screening: ChangeScreeningResult | None = None
    qa_report: QAReport | None = None
    exported_files: dict[str, Path] = {}

    try:
        if offline:
            _notify(
                progress_callback,
                "[2/7] Generating deterministic synthetic Sentinel-2 L2A fixtures "
                "(offline mode)...",
            )
            fixture_dir = resolved_cache_dir / "_offline_fixtures"
            pair = generate_synthetic_sentinel2_pair(
                output_dir=fixture_dir,
                aoi=aoi,
                before_item_id=config.acquisitions.before.item_id,
                after_item_id=config.acquisitions.after.item_id,
            )
        else:
            _notify(
                progress_callback,
                f"[2/7] Resolving configured STAC items from '{config.source.catalog}'...",
            )
            pair = resolve_configured_pair(config=config, aoi=aoi, client=stac_client)

        _notify(progress_callback, "[3/7] Ingesting required spectral bands and SCL cloud mask...")
        ingested = ingest_pair(
            pair=pair,
            aoi=aoi,
            cache_dir=resolved_cache_dir,
            force_download=force_download,
        )

        _notify(
            progress_callback,
            "[4/7] Aligning rasters, applying L2A scaling, and masking clouds via SCL...",
        )
        preprocessed = preprocess_pair(ingested=ingested, aoi=aoi, config=config.processing)

        _notify(
            progress_callback,
            "[5/7] Running signed ΔNDVI change screening, sensitivity sweep, and polygonization...",
        )
        screening = run_change_screening(
            ingested=ingested,
            preprocessed=preprocessed,
            aoi=aoi,
            analysis_config=config.analysis,
            quality_config=config.quality,
        )

        exported_files = export_change_outputs(
            result=screening,
            grid=preprocessed.grid,
            output_dir=run_dir,
            formats=config.outputs.formats,
        )

        _notify(progress_callback, "[6/7] Running independent Geospatial QA checks...")
        qa_report = evaluate_geospatial_qa(
            config=config,
            aoi=aoi,
            ingested=ingested,
            preprocessed=preprocessed,
            screening=screening,
        )
        enforce_qa_gate(qa_report, fail_on_critical=config.quality.fail_on_critical)

        _notify(progress_callback, "[7/7] Writing provenance manifest and HTML analysis report...")
        completed_at = datetime.now(UTC)
        manifest = build_provenance_manifest(
            run_id=run_id,
            execution_mode=execution_mode,
            started_at=started_at,
            completed_at=completed_at,
            execution_status=ExecutionStatus.SUCCESS,
            config=config,
            aoi=aoi,
            ingested=ingested,
            preprocessed=preprocessed,
            screening=screening,
            qa_report=qa_report,
            exported_files=exported_files,
        )

        report_path: Path | None = None
        if OutputFormat.HTML in config.outputs.formats:
            report_path = generate_html_report(
                output_dir=run_dir,
                config=config,
                aoi=aoi,
                ingested=ingested,
                preprocessed=preprocessed,
                screening=screening,
                qa_report=qa_report,
                manifest=manifest,
            )
            exported_files["analysis_report_html"] = report_path
            manifest = build_provenance_manifest(
                run_id=run_id,
                execution_mode=execution_mode,
                started_at=started_at,
                completed_at=datetime.now(UTC),
                execution_status=ExecutionStatus.SUCCESS,
                config=config,
                aoi=aoi,
                ingested=ingested,
                preprocessed=preprocessed,
                screening=screening,
                qa_report=qa_report,
                exported_files=exported_files,
            )

        manifest_path: Path | None = None
        if config.outputs.provenance:
            manifest_path = write_provenance_manifest(manifest, run_dir)

        return PipelineRunResult(
            run_id=run_id,
            run_dir=run_dir,
            execution_mode=execution_mode,
            config=config,
            aoi=aoi,
            ingested=ingested,
            preprocessed=preprocessed,
            screening=screening,
            qa_report=qa_report,
            manifest=manifest,
            manifest_path=manifest_path,
            report_path=report_path,
            exported_files=exported_files,
        )

    except QualityCheckError as exc:
        if config.outputs.provenance:
            failed_manifest = build_provenance_manifest(
                run_id=run_id,
                execution_mode=execution_mode,
                started_at=started_at,
                completed_at=datetime.now(UTC),
                execution_status=ExecutionStatus.FAILED_QA,
                config=config,
                aoi=aoi,
                ingested=ingested,
                preprocessed=preprocessed,
                screening=screening,
                qa_report=qa_report,
                exported_files=exported_files,
                errors=[str(exc)],
            )
            write_provenance_manifest(failed_manifest, run_dir)
        raise

    except EOFlowError as exc:
        if config.outputs.provenance:
            failed_manifest = build_provenance_manifest(
                run_id=run_id,
                execution_mode=execution_mode,
                started_at=started_at,
                completed_at=datetime.now(UTC),
                execution_status=ExecutionStatus.FAILED,
                config=config,
                aoi=aoi,
                ingested=ingested,
                preprocessed=preprocessed,
                screening=screening,
                qa_report=qa_report,
                exported_files=exported_files,
                errors=[str(exc)],
            )
            write_provenance_manifest(failed_manifest, run_dir)
        raise
