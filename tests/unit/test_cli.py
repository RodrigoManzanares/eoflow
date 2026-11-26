"""Unit tests for the EOFlow CLI."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from eoflow import __version__
from eoflow.cli import app

runner = CliRunner()


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "Earth Observation Change Detection and Quality Assurance Pipeline." in result.stdout


def test_cli_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert f"eoflow {__version__}" in result.stdout


def test_cli_doctor() -> None:
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "GDAL (via rasterio)" in result.stdout
    assert "PROJ (via pyproj)" in result.stdout
    assert "GEOS (via shapely)" in result.stdout
    assert "All core geospatial bindings loaded successfully." in result.stdout


def test_cli_validate_success() -> None:
    result = runner.invoke(app, ["validate", "examples/configs/sentinel-change.yaml"])
    assert result.exit_code == 0
    assert "VALID:" in result.stdout
    assert "EPSG:32630" in result.stdout


def test_cli_validate_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.yaml"
    result = runner.invoke(app, ["validate", str(missing)])
    assert result.exit_code == 1
    assert "Validation Error:" in result.stdout
