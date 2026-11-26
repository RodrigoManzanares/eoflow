"""Unit tests for STAC discovery, asset resolution, and acquisition screening."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pystac
import pytest
from shapely.geometry import box, mapping

from eoflow.config.loader import load_pipeline_config
from eoflow.discovery.stac import (
    evaluate_stac_item,
    resolve_configured_pair,
    search_candidate_acquisitions,
)
from eoflow.exceptions import DiscoveryError
from eoflow.processing.aoi import load_and_validate_aoi


def _make_mock_s2_item(
    item_id: str,
    dt: datetime,
    cloud_cover: float | None = 4.2,
    bounds: tuple[float, float, float, float] = (-3.80, 39.90, -3.50, 40.20),
    include_scl: bool = True,
    use_resolution_suffix: bool = True,
) -> pystac.Item:
    geom = mapping(box(*bounds))
    props: dict[str, Any] = {
        "platform": "sentinel-2a",
        "constellation": "sentinel-2",
        "s2:processing_baseline": "05.11",
        "s2:mgrs_tile": "30TVK",
        "view:sun_elevation": 58.4,
        "view:sun_azimuth": 149.2,
    }
    if cloud_cover is not None:
        props["eo:cloud_cover"] = cloud_cover

    item = pystac.Item(
        id=item_id,
        geometry=geom,
        bbox=list(bounds),
        datetime=dt,
        properties=props,
        collection="sentinel-2-l2a",
    )

    b04_key = "B04_10m" if use_resolution_suffix else "B04"
    b08_key = "B08_10m" if use_resolution_suffix else "B08"
    item.add_asset(
        b04_key,
        pystac.Asset(
            href=f"https://example.org/{item_id}/{b04_key}.jp2",
            media_type="image/jp2",
            extra_fields={"gsd": 10},
        ),
    )
    item.add_asset(
        b08_key,
        pystac.Asset(
            href=f"https://example.org/{item_id}/{b08_key}.jp2",
            media_type="image/jp2",
            extra_fields={"gsd": 10},
        ),
    )
    if include_scl:
        item.add_asset(
            "SCL_20m",
            pystac.Asset(
                href=f"https://example.org/{item_id}/SCL_20m.jp2",
                media_type="image/jp2",
                extra_fields={"gsd": 20},
            ),
        )
    return item


class FakeStacCatalog:
    """In-memory STAC catalog double for deterministic unit testing."""

    def __init__(self, items: list[pystac.Item]) -> None:
        self._by_id = {item.id: item for item in items}

    def get_item(self, collection_id: str, item_id: str) -> pystac.Item:
        if item_id not in self._by_id:
            raise DiscoveryError(f"Item '{item_id}' not found in '{collection_id}'.")
        return self._by_id[item_id]

    def search_items(
        self,
        collection_id: str,
        intersects_geojson: dict[str, Any],
        datetime_range: str,
        max_items: int = 100,
    ) -> list[pystac.Item]:
        return list(self._by_id.values())[:max_items]


def test_evaluate_valid_item_resolves_resolution_suffixed_assets() -> None:
    cfg = load_pipeline_config(Path("examples/configs/sentinel-change.yaml"))
    aoi = load_and_validate_aoi(cfg.resolve_aoi_path(), target_crs=cfg.processing.target_crs)

    item = _make_mock_s2_item(
        item_id="S2A_VALID_SCENE",
        dt=datetime(2025, 3, 15, 10, 58, tzinfo=UTC),
        cloud_cover=3.5,
        use_resolution_suffix=True,
    )
    evaluation = evaluate_stac_item(item, aoi, cfg)

    assert evaluation.selected is True
    assert evaluation.acquisition.aoi_coverage_fraction == pytest.approx(1.0)
    assert evaluation.acquisition.resolved_assets["B04"].asset_key == "B04_10m"
    assert evaluation.acquisition.resolved_assets["B08"].asset_key == "B08_10m"
    assert evaluation.acquisition.resolved_assets["SCL_20m"].asset_key == "SCL_20m"
    assert evaluation.reasons[0].startswith("SELECTED:")


def test_evaluate_rejects_high_cloud_cover_with_clear_reason() -> None:
    cfg = load_pipeline_config(Path("examples/configs/sentinel-change.yaml"))
    aoi = load_and_validate_aoi(cfg.resolve_aoi_path(), target_crs=cfg.processing.target_crs)

    cloudy_item = _make_mock_s2_item(
        item_id="S2A_CLOUDY_SCENE",
        dt=datetime(2025, 4, 2, 10, 58, tzinfo=UTC),
        cloud_cover=48.7,
    )
    evaluation = evaluate_stac_item(cloudy_item, aoi, cfg)

    assert evaluation.selected is False
    assert any("cloud cover 48.7% exceeds" in r for r in evaluation.reasons)


def test_evaluate_rejects_partial_aoi_coverage() -> None:
    cfg = load_pipeline_config(Path("examples/configs/sentinel-change.yaml"))
    aoi = load_and_validate_aoi(cfg.resolve_aoi_path(), target_crs=cfg.processing.target_crs)

    # Footprint covers only eastern half of [-3.655, -3.640]
    partial_item = _make_mock_s2_item(
        item_id="S2A_PARTIAL_TILE",
        dt=datetime(2025, 4, 10, 10, 58, tzinfo=UTC),
        cloud_cover=1.0,
        bounds=(-3.6475, 40.00, -3.50, 40.10),
    )
    evaluation = evaluate_stac_item(partial_item, aoi, cfg)

    assert evaluation.selected is False
    assert evaluation.acquisition.aoi_coverage_fraction == pytest.approx(0.5, abs=0.02)
    assert any("AOI coverage" in r and "below required threshold" in r for r in evaluation.reasons)


def test_evaluate_rejects_missing_scl_asset() -> None:
    cfg = load_pipeline_config(Path("examples/configs/sentinel-change.yaml"))
    aoi = load_and_validate_aoi(cfg.resolve_aoi_path(), target_crs=cfg.processing.target_crs)

    no_scl = _make_mock_s2_item(
        item_id="S2A_NO_SCL",
        dt=datetime(2025, 5, 1, 10, 58, tzinfo=UTC),
        include_scl=False,
    )
    evaluation = evaluate_stac_item(no_scl, aoi, cfg)

    assert evaluation.selected is False
    assert "SCL_20m" in evaluation.acquisition.missing_assets
    assert any("Missing required assets" in r for r in evaluation.reasons)


def test_resolve_configured_pair_and_candidate_search() -> None:
    cfg = load_pipeline_config(Path("examples/configs/sentinel-change.yaml"))
    aoi = load_and_validate_aoi(cfg.resolve_aoi_path(), target_crs=cfg.processing.target_crs)

    before = _make_mock_s2_item(
        item_id=cfg.acquisitions.before.item_id,
        dt=datetime(2025, 3, 15, 10, 58, tzinfo=UTC),
        cloud_cover=2.1,
    )
    after = _make_mock_s2_item(
        item_id=cfg.acquisitions.after.item_id,
        dt=datetime(2025, 7, 18, 10, 56, tzinfo=UTC),
        cloud_cover=5.0,
    )
    cloudy = _make_mock_s2_item(
        item_id="S2A_REJECTED_CLOUDY",
        dt=datetime(2025, 5, 10, 10, 58, tzinfo=UTC),
        cloud_cover=65.0,
    )

    fake_catalog = FakeStacCatalog([after, cloudy, before])

    pair = resolve_configured_pair(cfg, aoi, client=fake_catalog)
    assert pair.is_valid is True

    report = search_candidate_acquisitions(
        config=cfg,
        aoi=aoi,
        start_date="2025-03-01",
        end_date="2025-08-31",
        client=fake_catalog,
    )
    assert report.total_found == 3
    assert report.selected_count == 2
    assert report.rejected_count == 1
    # Results must be sorted chronologically
    assert [c.acquisition.item_id for c in report.candidates] == [
        cfg.acquisitions.before.item_id,
        "S2A_REJECTED_CLOUDY",
        cfg.acquisitions.after.item_id,
    ]
