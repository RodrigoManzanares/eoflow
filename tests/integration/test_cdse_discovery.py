"""Optional live network test against the Copernicus Data Space Ecosystem STAC API."""

from __future__ import annotations

from pathlib import Path

import pytest

from eoflow.config.loader import load_pipeline_config
from eoflow.discovery.stac import search_candidate_acquisitions
from eoflow.processing.aoi import load_and_validate_aoi


@pytest.mark.cdse
def test_live_cdse_stac_discovery() -> None:
    cfg = load_pipeline_config(Path("examples/configs/sentinel-change.yaml"))
    aoi = load_and_validate_aoi(cfg.resolve_aoi_path(), target_crs=cfg.processing.target_crs)

    report = search_candidate_acquisitions(
        config=cfg,
        aoi=aoi,
        start_date="2025-03-01",
        end_date="2025-07-31",
        max_items=25,
    )
    assert report.total_found > 0
    assert report.selected_count >= 2
