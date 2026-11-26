"""Unit tests for YAML pipeline configuration loading and Pydantic validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from eoflow.config.loader import load_pipeline_config
from eoflow.exceptions import ConfigurationError


def test_load_example_config() -> None:
    cfg = load_pipeline_config(Path("examples/configs/sentinel-change.yaml"))
    assert cfg.name == "aranjuez-sentinel-ndvi-screening"
    assert cfg.processing.target_crs == "EPSG:32630"
    assert cfg.processing.bands == ["B04", "B08"]
    assert cfg.processing.cloud_masking.excluded_classes == [0, 1, 3, 8, 9, 10, 11]
    assert cfg.analysis.threshold == 0.15


def test_rejects_geographic_target_crs(tmp_path: Path) -> None:
    cfg_file = tmp_path / "bad_crs.yaml"
    cfg_file.write_text(
        """
name: test-bad-crs
aoi:
  file: examples/aoi/aranjuez-parcel.geojson
acquisitions:
  before:
    item_id: "ITEM_A"
  after:
    item_id: "ITEM_B"
processing:
  target_crs: EPSG:4326
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="geographic, not projected"):
        load_pipeline_config(cfg_file)


def test_rejects_identical_before_and_after_items(tmp_path: Path) -> None:
    cfg_file = tmp_path / "same_items.yaml"
    cfg_file.write_text(
        """
name: test-same-items
aoi:
  file: examples/aoi/aranjuez-parcel.geojson
acquisitions:
  before:
    item_id: "SAME_ITEM_ID"
  after:
    item_id: "SAME_ITEM_ID"
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="distinct STAC items"):
        load_pipeline_config(cfg_file)


def test_rejects_bands_missing_ndvi_requirements(tmp_path: Path) -> None:
    cfg_file = tmp_path / "missing_b08.yaml"
    cfg_file.write_text(
        """
name: test-bands
aoi:
  file: examples/aoi/aranjuez-parcel.geojson
acquisitions:
  before:
    item_id: "ITEM_A"
  after:
    item_id: "ITEM_B"
processing:
  bands: ["B02", "B03", "B04"]
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="must include"):
        load_pipeline_config(cfg_file)


def test_reconciles_optional_scl_classes_2_and_7(tmp_path: Path) -> None:
    cfg_file = tmp_path / "strict_scl.yaml"
    cfg_file.write_text(
        """
name: test-strict-scl
aoi:
  file: examples/aoi/aranjuez-parcel.geojson
acquisitions:
  before:
    item_id: "ITEM_A"
  after:
    item_id: "ITEM_B"
processing:
  cloud_masking:
    exclude_dark_pixels: true
    exclude_unclassified: true
""",
        encoding="utf-8",
    )
    cfg = load_pipeline_config(cfg_file)
    assert 2 in cfg.processing.cloud_masking.excluded_classes
    assert 7 in cfg.processing.cloud_masking.excluded_classes
