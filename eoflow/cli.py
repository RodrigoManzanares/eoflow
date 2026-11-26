"""Command-line interface for EOFlow."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Annotated

import numpy
import pyproj
import pystac_client
import rasterio
import shapely
import typer
from rich.console import Console
from rich.table import Table

from eoflow import __version__
from eoflow.config.loader import load_pipeline_config
from eoflow.discovery.stac import resolve_configured_pair, search_candidate_acquisitions
from eoflow.exceptions import EOFlowError
from eoflow.pipeline import execute_pipeline
from eoflow.processing.aoi import load_and_validate_aoi
from eoflow.provenance.manifest import find_manifest_by_run_id

app = typer.Typer(
    name="eoflow",
    help="Earth Observation Change Detection and Quality Assurance Pipeline.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _status_markup(status: str) -> str:
    upper = status.upper()
    if upper in {"PASS", "SUCCESS"}:
        return f"[bold green]{upper}[/bold green]"
    if upper == "WARNING":
        return f"[bold yellow]{upper}[/bold yellow]"
    if upper in {"FAIL", "FAILED", "FAILED_QA"}:
        return f"[bold red]{upper}[/bold red]"
    return f"[dim]{upper}[/dim]"


@app.command()
def version() -> None:
    """Print the installed EOFlow version."""
    console.print(f"eoflow {__version__}")


@app.command()
def doctor() -> None:
    """Verify Python runtime and native geospatial library bindings (GDAL, PROJ, GEOS)."""
    table = Table(title="EOFlow Environment Diagnostics")
    table.add_column("Component", style="bold cyan")
    table.add_column("Version / Info", style="green")

    rows = [
        ("EOFlow", __version__),
        ("Python", sys.version.split()[0]),
        ("Platform", f"{platform.system()} {platform.machine()}"),
        ("rasterio", rasterio.__version__),
        ("GDAL (via rasterio)", rasterio.__gdal_version__),
        ("pyproj", pyproj.__version__),
        ("PROJ (via pyproj)", pyproj.proj_version_str),
        ("shapely", shapely.__version__),
        ("GEOS (via shapely)", shapely.geos_version_string),
        ("numpy", numpy.__version__),
        ("pystac-client", pystac_client.__version__),
    ]

    for component, info in rows:
        table.add_row(component, info)

    console.print(table)
    console.print("[bold green]OK:[/bold green] All core geospatial bindings loaded successfully.")


@app.command()
def validate(
    config_path: Annotated[
        Path,
        typer.Argument(help="Path to the EOFlow YAML pipeline configuration file."),
    ],
) -> None:
    """Validate pipeline YAML configuration and referenced AOI GeoJSON geometry."""
    try:
        config = load_pipeline_config(config_path)
        aoi_path = config.resolve_aoi_path(config_path)
        aoi = load_and_validate_aoi(
            aoi_path=aoi_path,
            target_crs=config.processing.target_crs,
            max_area_km2=config.aoi.max_area_km2,
        )
    except EOFlowError as exc:
        console.print(f"[bold red]Validation Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title=f"Validated Pipeline Configuration: {config.name}")
    table.add_column("Parameter", style="bold cyan")
    table.add_column("Value", style="white")

    table.add_row("Catalog / Collection", f"{config.source.catalog} ({config.source.collection})")
    table.add_row("Before Item ID", config.acquisitions.before.item_id)
    table.add_row("After Item ID", config.acquisitions.after.item_id)
    table.add_row("AOI File", str(aoi.source_path))
    table.add_row(
        "AOI Area",
        f"{aoi.area_m2:,.1f} m² ({aoi.area_hectares:,.2f} ha / {aoi.area_km2:.4f} km²)",
    )
    table.add_row(
        "AOI WGS84 Bounds",
        (
            f"[{aoi.bbox_wgs84.min_x:.5f}, {aoi.bbox_wgs84.min_y:.5f}, "
            f"{aoi.bbox_wgs84.max_x:.5f}, {aoi.bbox_wgs84.max_y:.5f}]"
        ),
    )
    table.add_row("Resolved Target CRS", aoi.target_crs)
    table.add_row("Target Resolution", f"{config.processing.target_resolution} m")
    table.add_row("Optical Bands", ", ".join(config.processing.bands))
    table.add_row(
        "Cloud Masking",
        (
            f"enabled={config.processing.cloud_masking.enabled}, "
            f"asset={config.processing.cloud_masking.scl_asset}, "
            f"excluded_scl={config.processing.cloud_masking.excluded_classes}"
        ),
    )
    table.add_row(
        "Change Screening",
        (
            f"algorithm={config.analysis.algorithm.value}, "
            f"|ΔNDVI| >= {config.analysis.threshold}, "
            f"min_area={config.analysis.min_change_area_m2} m²"
        ),
    )

    console.print(table)
    console.print("[bold green]VALID:[/bold green] Configuration and AOI passed all checks.")


@app.command()
def discover(
    config_path: Annotated[
        Path,
        typer.Argument(help="Path to the EOFlow YAML pipeline configuration file."),
    ],
    search: Annotated[
        bool,
        typer.Option(
            "--search",
            help=(
                "Experimental: search candidate scenes over a date range "
                "instead of resolving configured IDs."
            ),
        ),
    ] = False,
    start_date: Annotated[
        str,
        typer.Option("--start", help="Start date (YYYY-MM-DD) when using --search."),
    ] = "2025-03-01",
    end_date: Annotated[
        str,
        typer.Option("--end", help="End date (YYYY-MM-DD) when using --search."),
    ] = "2025-08-31",
    show_assets: Annotated[
        bool,
        typer.Option(
            "--show-assets",
            help="Display exact resolved asset keys and download URIs.",
        ),
    ] = False,
) -> None:
    """Inspect configured STAC acquisitions or search candidate scenes over the AOI."""
    try:
        config = load_pipeline_config(config_path)
        aoi_path = config.resolve_aoi_path(config_path)
        aoi = load_and_validate_aoi(
            aoi_path=aoi_path,
            target_crs=config.processing.target_crs,
            max_area_km2=config.aoi.max_area_km2,
        )

        if search:
            report = search_candidate_acquisitions(
                config=config,
                aoi=aoi,
                start_date=start_date,
                end_date=end_date,
            )
            table = Table(
                title=(
                    f"STAC Candidate Search ({start_date} to {end_date}) — "
                    f"{report.selected_count}/{report.total_found} Selected"
                )
            )
            table.add_column("Date (UTC)", style="cyan", no_wrap=True)
            table.add_column("STAC Item ID", style="white", overflow="fold")
            table.add_column("Tile", style="magenta", no_wrap=True)
            table.add_column("Cloud %", justify="right", no_wrap=True)
            table.add_column("AOI Cov %", justify="right", no_wrap=True)
            table.add_column("Decision & Rationale")

            for cand in report.candidates:
                acq = cand.acquisition
                status_style = "green" if cand.selected else "yellow"
                cloud_str = (
                    f"{acq.cloud_cover_pct:.1f}%" if acq.cloud_cover_pct is not None else "N/A"
                )
                table.add_row(
                    acq.datetime_utc.strftime("%Y-%m-%d %H:%M"),
                    acq.item_id,
                    acq.mgrs_tile or "N/A",
                    cloud_str,
                    f"{acq.aoi_coverage_fraction * 100:.1f}%",
                    f"[{status_style}]{' | '.join(cand.reasons)}[/{status_style}]",
                )

            console.print(table)
            if show_assets:
                first_selected = next((c for c in report.candidates if c.selected), None)
                if first_selected is not None:
                    console.print(
                        f"\n[bold cyan]Sample Asset URIs ({first_selected.acquisition.item_id}):"
                        "[/bold cyan]"
                    )
                    for logical, asset in first_selected.acquisition.resolved_assets.items():
                        console.print(f"  {logical} ({asset.asset_key}): {asset.href}")
            return

        pair = resolve_configured_pair(config=config, aoi=aoi)
    except EOFlowError as exc:
        console.print(f"[bold red]Discovery Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title=f"Resolved Configured Acquisitions: {config.name}")
    table.add_column("Role", style="bold cyan", no_wrap=True)
    table.add_column("Item ID", style="white", overflow="fold")
    table.add_column("Date (UTC)", style="cyan", no_wrap=True)
    table.add_column("Baseline", style="magenta", no_wrap=True)
    table.add_column("Cloud %", justify="right", no_wrap=True)
    table.add_column("AOI Cov %", justify="right", no_wrap=True)
    table.add_column("Status & Rationale")

    for role, evaluation in (("BEFORE", pair.before), ("AFTER", pair.after)):
        acq = evaluation.acquisition
        status_style = "bold green" if evaluation.selected else "bold red"
        cloud_str = f"{acq.cloud_cover_pct:.1f}%" if acq.cloud_cover_pct is not None else "N/A"
        table.add_row(
            role,
            acq.item_id,
            acq.datetime_utc.strftime("%Y-%m-%d %H:%M"),
            acq.processing_baseline or "N/A",
            cloud_str,
            f"{acq.aoi_coverage_fraction * 100:.1f}%",
            f"[{status_style}]{' | '.join(evaluation.reasons)}[/{status_style}]",
        )

    console.print(table)
    if show_assets:
        for role, evaluation in (("BEFORE", pair.before), ("AFTER", pair.after)):
            console.print(f"\n[bold cyan]{role} Asset URIs:[/bold cyan]")
            for logical, asset in evaluation.acquisition.resolved_assets.items():
                console.print(f"  {logical} ({asset.asset_key}): {asset.href}")
    if not pair.is_valid:
        raise typer.Exit(code=1)


@app.command()
def run(
    config_path: Annotated[
        Path,
        typer.Argument(help="Path to the EOFlow YAML pipeline configuration file."),
    ],
    offline: Annotated[
        bool,
        typer.Option(
            "--offline",
            help=(
                "Run end-to-end using deterministic synthetic Sentinel-2 fixtures "
                "(no network or CDSE credentials required)."
            ),
        ),
    ] = False,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", "-o", help="Override outputs.directory from the YAML config."),
    ] = None,
    cache_dir: Annotated[
        Path | None,
        typer.Option("--cache-dir", help="Custom local cache directory for downloaded bands."),
    ] = None,
    force_download: Annotated[
        bool,
        typer.Option("--force-download", help="Ignore cached raster files and re-ingest assets."),
    ] = False,
    open_report: Annotated[
        bool,
        typer.Option(
            "--open-report", help="Open the generated HTML report in the default browser."
        ),
    ] = False,
) -> None:
    """Execute an EOFlow Earth Observation change-screening pipeline end-to-end."""

    def _on_progress(step_msg: str) -> None:
        console.print(f"[cyan]{step_msg}[/cyan]")

    try:
        result = execute_pipeline(
            config_path=config_path,
            offline=offline,
            output_dir_override=output_dir,
            cache_dir=cache_dir,
            force_download=force_download,
            progress_callback=_on_progress,
        )
    except EOFlowError as exc:
        console.print(f"[bold red]Pipeline Execution Failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    summary = result.screening.summary
    qa = result.qa_report

    table = Table(title=f"EOFlow Run Summary — {result.run_id}")
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")

    table.add_row("Execution Mode", result.execution_mode)
    table.add_row("Run Directory", str(result.run_dir))
    table.add_row("Duration", f"{result.manifest.duration_seconds:.2f} s")
    table.add_row(
        "Geospatial QA",
        (
            f"{_status_markup(qa.overall_status.value)} "
            f"({qa.passed_count}/{qa.total_checks} passed, "
            f"{qa.warning_count} warnings, {qa.failed_count} failed)"
        ),
    )
    table.add_row(
        "Joint Valid Pixels",
        f"{result.preprocessed.joint_valid_fraction * 100:.1f}% "
        f"({summary.joint_valid_pixels}/{summary.aoi_total_pixels} px)",
    )
    table.add_row(
        "Candidate Polygons",
        f"{summary.total_candidate_polygons} total "
        f"({summary.increase_polygon_count} increase / {summary.decrease_polygon_count} decrease)",
    )
    table.add_row(
        "Candidate Area",
        f"{summary.total_candidate_area_m2:,.1f} m² "
        f"({summary.valid_aoi_candidate_pct:.2f}% of valid AOI)",
    )
    if result.report_path is not None:
        table.add_row("HTML Report", str(result.report_path))
    if result.manifest_path is not None:
        table.add_row("Provenance Manifest", str(result.manifest_path))

    console.print(table)
    if result.manifest.warnings:
        console.print("[bold yellow]Warnings:[/bold yellow]")
        for warn in result.manifest.warnings:
            console.print(f"  - {warn}")

    console.print(f"[bold green]COMPLETE:[/bold green] Run '{result.run_id}' finished.")
    console.print(f"Inspect later with: eoflow inspect {result.run_id}", soft_wrap=True)

    if open_report and result.report_path is not None:
        typer.launch(str(result.report_path.resolve()))


@app.command()
def inspect(
    run_id: Annotated[
        str,
        typer.Argument(help="Run ID to inspect (directory name or manifest run_id)."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            "-o",
            help="Base output directory containing EOFlow run folders.",
        ),
    ] = Path("output"),
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print the complete provenance manifest as raw JSON."),
    ] = False,
) -> None:
    """Inspect provenance metadata, QA outcomes, and output checksums for a previous run."""
    try:
        manifest = find_manifest_by_run_id(base_output_dir=output_dir, run_id=run_id)
    except EOFlowError as exc:
        console.print(f"[bold red]Inspect Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if as_json:
        print(json.dumps(manifest.model_dump(mode="json"), indent=2))
        return

    meta_table = Table(title=f"EOFlow Provenance Inspection — {manifest.run_id}")
    meta_table.add_column("Field", style="bold cyan")
    meta_table.add_column("Value")

    meta_table.add_row("Schema Version", manifest.schema_version)
    meta_table.add_row("Pipeline Name", manifest.pipeline_name)
    meta_table.add_row("Execution Mode", manifest.execution_mode)
    meta_table.add_row("Execution Status", _status_markup(manifest.execution_status.value))
    meta_table.add_row("Started (UTC)", manifest.started_at_utc)
    meta_table.add_row("Completed (UTC)", manifest.completed_at_utc)
    meta_table.add_row("Duration", f"{manifest.duration_seconds:.2f} s")
    meta_table.add_row(
        "AOI",
        f"{manifest.aoi.file_path} "
        f"({manifest.aoi.area_hectares:.2f} ha, {manifest.aoi.target_crs})",
    )
    meta_table.add_row(
        "Environment",
        (
            f"EOFlow {manifest.environment.eoflow_version} | "
            f"Python {manifest.environment.python_version} | "
            f"GDAL {manifest.environment.libraries.get('gdal', 'N/A')} | "
            f"PROJ {manifest.environment.libraries.get('proj', 'N/A')}"
        ),
    )
    console.print(meta_table)

    if manifest.acquisitions:
        acq_table = Table(title="Acquisitions")
        acq_table.add_column("Role", style="bold cyan")
        acq_table.add_column("Item ID", overflow="fold")
        acq_table.add_column("Datetime (UTC)")
        acq_table.add_column("Cloud %", justify="right")
        acq_table.add_column("AOI Valid %", justify="right")
        for acq in manifest.acquisitions:
            cc = f"{acq.cloud_cover_pct:.1f}%" if acq.cloud_cover_pct is not None else "N/A"
            vf = (
                f"{acq.valid_pixel_fraction * 100:.1f}%"
                if acq.valid_pixel_fraction is not None
                else "N/A"
            )
            acq_table.add_row(acq.role.upper(), acq.item_id, acq.datetime_utc, cc, vf)
        console.print(acq_table)

    if manifest.qa_report is not None:
        qa_table = Table(
            title=(
                f"Geospatial QA — {manifest.qa_report.overall_status.value} "
                f"({manifest.qa_report.passed_count}/{manifest.qa_report.total_checks} passed)"
            )
        )
        qa_table.add_column("Check ID", style="bold cyan", no_wrap=True)
        qa_table.add_column("Stage", no_wrap=True)
        qa_table.add_column("Status", no_wrap=True)
        qa_table.add_column("Severity", no_wrap=True)
        qa_table.add_column("Explanation")
        for check in manifest.qa_report.checks:
            qa_table.add_row(
                check.check_id,
                check.category.value.upper(),
                _status_markup(check.status.value),
                check.severity.value,
                check.explanation,
            )
        console.print(qa_table)

    if manifest.outputs:
        out_table = Table(title="Output Artifacts & SHA-256 Checksums")
        out_table.add_column("Artifact", style="bold cyan")
        out_table.add_column("Size (bytes)", justify="right")
        out_table.add_column("SHA-256 (prefix)")
        out_table.add_column("Path", overflow="fold")
        for item in manifest.outputs:
            out_table.add_row(item.name, f"{item.size_bytes:,}", item.sha256[:16], item.path)
        console.print(out_table)

    if manifest.errors:
        console.print("[bold red]Errors:[/bold red]")
        for err in manifest.errors:
            console.print(f"  - {err}")


if __name__ == "__main__":
    app()
