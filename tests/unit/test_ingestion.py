"""Unit tests for asset ingestion, caching, credentials, and offline fixtures."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from eoflow.config.loader import load_pipeline_config
from eoflow.discovery.models import DiscoveredAsset
from eoflow.exceptions import IngestionError
from eoflow.ingestion.auth import CDSECredentials, load_cdse_credentials
from eoflow.ingestion.downloader import compute_sha256, ingest_asset, ingest_pair
from eoflow.ingestion.fixtures import generate_synthetic_sentinel2_pair
from eoflow.processing.aoi import load_and_validate_aoi


def test_synthetic_fixture_generation_and_pair_ingestion(tmp_path: Path) -> None:
    cfg = load_pipeline_config(Path("examples/configs/sentinel-change.yaml"))
    aoi = load_and_validate_aoi(cfg.resolve_aoi_path(), target_crs=cfg.processing.target_crs)

    fixture_dir = tmp_path / "fixtures"
    cache_dir = tmp_path / "cache"
    pair = generate_synthetic_sentinel2_pair(fixture_dir, aoi)

    ingested = ingest_pair(pair=pair, aoi=aoi, cache_dir=cache_dir)

    assert set(ingested.before.assets.keys()) == {"B04", "B08", "B03", "B02", "SCL_20m"}
    assert ingested.before.assets["B04"].native_resolution_m == pytest.approx((10.0, 10.0))
    assert ingested.before.assets["SCL_20m"].native_resolution_m == pytest.approx((20.0, 20.0))
    assert ingested.before.assets["B04"].native_crs == "EPSG:32630"
    assert ingested.before.assets["B04"].from_cache is False
    assert len(ingested.before.assets["B04"].sha256) == 64

    # Second run must hit local cache and preserve identical SHA-256
    ingested_cached = ingest_pair(pair=pair, aoi=aoi, cache_dir=cache_dir)
    assert ingested_cached.before.assets["B04"].from_cache is True
    assert ingested_cached.before.assets["B04"].sha256 == ingested.before.assets["B04"].sha256


def test_s3_ingestion_requires_credentials(tmp_path: Path) -> None:
    cfg = load_pipeline_config(Path("examples/configs/sentinel-change.yaml"))
    aoi = load_and_validate_aoi(cfg.resolve_aoi_path(), target_crs=cfg.processing.target_crs)

    s3_asset = DiscoveredAsset(
        logical_name="B04",
        asset_key="B04_10m",
        href="s3://eodata/Sentinel-2/MSI/L2A/fake/B04_10m.jp2",
    )
    empty_creds = CDSECredentials()

    with pytest.raises(IngestionError, match="requires CDSE S3 credentials"):
        ingest_asset(
            item_id="S2A_TEST",
            asset=s3_asset,
            aoi=aoi,
            cache_dir=tmp_path / "cache",
            credentials=empty_creds,
        )


def test_http_ingestion_downloads_and_verifies_geotiff(tmp_path: Path) -> None:
    cfg = load_pipeline_config(Path("examples/configs/sentinel-change.yaml"))
    aoi = load_and_validate_aoi(cfg.resolve_aoi_path(), target_crs=cfg.processing.target_crs)

    pair = generate_synthetic_sentinel2_pair(tmp_path / "fixtures", aoi)
    sample_local_uri = pair.before.acquisition.resolved_assets["B04"].href
    # Read real GeoTIFF bytes from the generated fixture
    local_tif = Path(sample_local_uri.replace("file:///", ""))
    if not local_tif.exists():
        local_tif = Path("/" + str(local_tif))
    tif_bytes = local_tif.read_bytes()

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=tif_bytes)

    http_asset = DiscoveredAsset(
        logical_name="B04",
        asset_key="B04_10m",
        href="https://example.org/sentinel2/B04_10m.tif",
    )
    result = ingest_asset(
        item_id="S2A_HTTP_TEST",
        asset=http_asset,
        aoi=aoi,
        cache_dir=tmp_path / "cache",
        credentials=CDSECredentials(),
        http_transport=httpx.MockTransport(_mock_handler),
    )

    assert result.local_path.is_file()
    assert result.sha256 == compute_sha256(local_tif)
    assert result.native_crs == "EPSG:32630"


def test_load_cdse_credentials_from_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "CDSE_S3_ACCESS_KEY",
        "CDSE_S3_SECRET_KEY",
        "CDSE_S3_ENDPOINT",
        "CDSE_USERNAME",
        "CDSE_PASSWORD",
    ):
        monkeypatch.delenv(var, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "CDSE_S3_ACCESS_KEY=my_access_key\n"
        "CDSE_S3_SECRET_KEY=my_secret_key\n"
        "CDSE_S3_ENDPOINT=https://eodata.dataspace.copernicus.eu\n",
        encoding="utf-8",
    )

    creds = load_cdse_credentials(dotenv_path=env_file)
    assert creds.has_s3 is True
    assert creds.has_oauth is False
    assert creds.s3_endpoint_host == "eodata.dataspace.copernicus.eu"
