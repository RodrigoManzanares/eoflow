"""End-to-end integration tests for the EOFlow pipeline and CLI using offline fixtures."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from eoflow.cli import app
from eoflow.exceptions import QualityCheckError
from eoflow.ingestion.downloader import compute_sha256
from eoflow.pipeline import execute_pipeline
from eoflow.provenance.manifest import MANIFEST_FILENAME, load_provenance_manifest
from eoflow.provenance.models import ExecutionStatus

runner = CliRunner()


@pytest.mark.integration
def test_execute_pipeline_offline_end_to_end(tmp_path: Path) -> None:
    config_path = Path("examples/configs/sentinel-change.yaml")
    out_base = tmp_path / "output"
    cache_dir = tmp_path / "cache"

    result = execute_pipeline(
        config_path=config_path,
        offline=True,
        output_dir_override=out_base,
        cache_dir=cache_dir,
    )

    assert result.execution_mode == "offline-fixture"
    assert result.qa_report.critical_failure_count == 0
    assert result.manifest_path is not None and result.manifest_path.is_file()
    assert result.report_path is not None and result.report_path.is_file()

    # Verify all declared artifacts exist and match their recorded SHA-256 hashes
    expected_keys = {
        "ndvi_before_tif",
        "ndvi_after_tif",
        "delta_ndvi_tif",
        "change_mask_tif",
        "change_candidates_geojson",
        "analysis_report_html",
    }
    assert expected_keys.issubset(set(result.exported_files.keys()))

    loaded_manifest = load_provenance_manifest(result.manifest_path)
    assert loaded_manifest.execution_status == ExecutionStatus.SUCCESS
    artifact_by_name = {item.name: item for item in loaded_manifest.outputs}
    assert expected_keys.issubset(set(artifact_by_name.keys()))

    for name, path in result.exported_files.items():
        assert path.is_file()
        assert artifact_by_name[name].sha256 == compute_sha256(path)


@pytest.mark.integration
def test_execute_pipeline_persists_failed_qa_manifest_on_critical_failure(tmp_path: Path) -> None:
    # Configure an impossible 99.9% clear-pixel requirement against the ~3% cloudy synthetic scene
    strict_cfg_path = tmp_path / "strict_qa.yaml"
    strict_cfg_path.write_text(
        f"""
name: strict-qa-halt-test
aoi:
  file: {Path("examples/aoi/aranjuez-parcel.geojson").resolve().as_posix()}
acquisitions:
  before:
    item_id: "SYNTH_A"
  after:
    item_id: "SYNTH_B"
processing:
  target_crs: EPSG:32630
  target_resolution: 10
  min_valid_pixel_fraction: 0.999
quality:
  fail_on_critical: true
outputs:
  directory: {(tmp_path / "out").as_posix()}
""",
        encoding="utf-8",
    )

    with pytest.raises(QualityCheckError, match="QA-IN-009"):
        execute_pipeline(
            config_path=strict_cfg_path,
            offline=True,
            cache_dir=tmp_path / "cache",
        )

    manifests = list((tmp_path / "out").rglob(MANIFEST_FILENAME))
    assert len(manifests) == 1
    failed_manifest = load_provenance_manifest(manifests[0])
    assert failed_manifest.execution_status == ExecutionStatus.FAILED_QA
    assert failed_manifest.qa_report is not None
    assert failed_manifest.qa_report.critical_failure_count >= 1
    assert any("QA-IN-009" in err for err in failed_manifest.errors)


@pytest.mark.integration
def test_cli_run_offline_and_inspect_workflow(tmp_path: Path) -> None:
    out_base = tmp_path / "cli_out"
    cache_dir = tmp_path / "cli_cache"

    run_res = runner.invoke(
        app,
        [
            "run",
            "examples/configs/sentinel-change.yaml",
            "--offline",
            "--output-dir",
            str(out_base),
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert run_res.exit_code == 0, run_res.stdout
    assert "COMPLETE:" in run_res.stdout

    match = re.search(r"eoflow inspect (\S+)", run_res.stdout)
    assert match is not None
    run_id = match.group(1)

    inspect_res = runner.invoke(app, ["inspect", run_id, "--output-dir", str(out_base)])
    assert inspect_res.exit_code == 0, inspect_res.stdout
    assert run_id in inspect_res.stdout
    assert "SUCCESS" in inspect_res.stdout
    assert "QA-IN-001" in inspect_res.stdout

    inspect_res = runner.invoke(app, ["inspect", run_id, "--output-dir", str(out_base)])
    assert inspect_res.exit_code == 0, inspect_res.stdout
    normalized_inspect = "".join(inspect_res.stdout.split())
    assert run_id in normalized_inspect
    assert "SUCCESS" in inspect_res.stdout
    assert "QA-IN-001" in inspect_res.stdout
