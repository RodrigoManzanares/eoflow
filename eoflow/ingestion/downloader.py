"""Selective asset downloading, AOI-buffered S3 extraction, caching, and SHA-256 verification."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import httpx
import rasterio
from rasterio.windows import Window, from_bounds

from eoflow.discovery.models import DiscoveredAcquisition, DiscoveredAsset, PairResolutionResult
from eoflow.exceptions import IngestionError
from eoflow.ingestion.auth import (
    CDSECredentials,
    fetch_cdse_oauth_token,
    load_cdse_credentials,
)
from eoflow.ingestion.models import IngestedAcquisition, IngestedAsset, IngestedPair
from eoflow.processing.aoi import WGS84_EPSG, AOIContext
from eoflow.processing.crs import reproject_geometry

HASH_CHUNK_SIZE = 1024 * 1024  # 1 MiB


def compute_sha256(file_path: Path) -> str:
    """Compute the SHA-256 hex digest of a local file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK_SIZE):
            hasher.update(chunk)
    return hasher.hexdigest()


def _inspect_local_raster(
    local_path: Path,
    asset: DiscoveredAsset,
    from_cache: bool,
    clipped_to_aoi_buffer: bool,
) -> IngestedAsset:
    """Read raster metadata and compute SHA-256 for a cached local asset file."""
    try:
        with rasterio.open(local_path) as src:
            if src.crs is None:
                raise IngestionError(f"Ingested raster '{local_path}' has no CRS metadata.")
            epsg = src.crs.to_epsg()
            native_crs = f"EPSG:{epsg}" if epsg is not None else src.crs.to_wkt()
            res_x, res_y = src.res
            width = int(src.width)
            height = int(src.height)
            dtype = str(src.dtypes[0])
            nodata = float(src.nodata) if src.nodata is not None else None
    except IngestionError:
        raise
    except Exception as exc:
        raise IngestionError(f"Failed to read ingested raster '{local_path}': {exc}") from exc

    return IngestedAsset(
        logical_name=asset.logical_name,
        asset_key=asset.asset_key,
        source_href=asset.href,
        local_path=local_path,
        sha256=compute_sha256(local_path),
        size_bytes=local_path.stat().st_size,
        from_cache=from_cache,
        clipped_to_aoi_buffer=clipped_to_aoi_buffer,
        native_crs=native_crs,
        native_resolution_m=(abs(float(res_x)), abs(float(res_y))),
        width=width,
        height=height,
        dtype=dtype,
        nodata=nodata,
    )


def _resolve_local_source_path(href: str) -> Path | None:
    """Return a local Path if href is a filesystem path or file:// URI, else None."""
    parsed = urlparse(href)
    if parsed.scheme == "file":
        raw_path = unquote(parsed.path)
        # On Windows, file:///C:/path produces leading slash before drive letter
        if len(raw_path) >= 3 and raw_path[0] == "/" and raw_path[2] == ":":
            raw_path = raw_path[1:]
        return Path(raw_path)
    if parsed.scheme in {"", "c", "d", "e", "f"} or (len(parsed.scheme) == 1 and href[1:2] == ":"):
        return Path(href)
    return None


def _extract_aoi_window_geotiff(
    source_uri: str,
    dest_path: Path,
    aoi: AOIContext,
    buffer_m: float,
    gdal_env: dict[str, str],
    aws_session: Any = None,
) -> None:
    """Read an AOI-buffered window from a raster URI and write a lossless GeoTIFF chip."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".tmp.tif")

    env_kwargs: dict[str, Any] = dict(gdal_env)
    if aws_session is not None:
        env_kwargs["session"] = aws_session

    try:
        with rasterio.Env(**env_kwargs), rasterio.open(source_uri) as src:
            if src.crs is None:
                raise IngestionError(f"Remote raster '{source_uri}' has no CRS metadata.")

            aoi_in_src_crs = reproject_geometry(aoi.geometry_wgs84, WGS84_EPSG, src.crs.to_wkt())
            buffered_geom = aoi_in_src_crs.buffer(buffer_m)
            min_x, min_y, max_x, max_y = buffered_geom.bounds

            raw_win = from_bounds(min_x, min_y, max_x, max_y, transform=src.transform)
            full_win = Window(0, 0, src.width, src.height)
            clipped_win = raw_win.intersection(full_win).round_offsets().round_lengths()

            if clipped_win.width <= 0 or clipped_win.height <= 0:
                raise IngestionError(f"AOI does not overlap raster bounds for '{source_uri}'.")

            data = src.read(1, window=clipped_win)
            win_transform = src.window_transform(clipped_win)

            profile = {
                "driver": "GTiff",
                "height": int(clipped_win.height),
                "width": int(clipped_win.width),
                "count": 1,
                "dtype": src.dtypes[0],
                "crs": src.crs,
                "transform": win_transform,
                "nodata": src.nodata,
                "compress": "DEFLATE",
            }
            with rasterio.open(tmp_path, "w", **profile) as dst:
                dst.write(data, 1)

        tmp_path.replace(dest_path)
    except IngestionError:
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise IngestionError(
            f"Failed to extract AOI window from '{source_uri}' into '{dest_path}': {exc}"
        ) from exc


def _download_http_asset(
    url: str,
    dest_path: Path,
    bearer_token: str | None = None,
    timeout_s: float = 120.0,
    transport: httpx.BaseTransport | None = None,
) -> None:
    """Stream-download a remote HTTP(S) asset to disk atomically."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".download.tmp")
    headers = {"Authorization": f"Bearer {bearer_token}"} if bearer_token else {}

    try:
        with (
            httpx.Client(timeout=timeout_s, follow_redirects=True, transport=transport) as client,
            client.stream("GET", url, headers=headers) as response,
        ):
            response.raise_for_status()
            with tmp_path.open("wb") as handle:
                for chunk in response.iter_bytes(chunk_size=HASH_CHUNK_SIZE):
                    handle.write(chunk)
        tmp_path.replace(dest_path)
    except httpx.HTTPError as exc:
        tmp_path.unlink(missing_ok=True)
        raise IngestionError(f"HTTP download failed for '{url}': {exc}") from exc
    except OSError as exc:
        tmp_path.unlink(missing_ok=True)
        raise IngestionError(f"Disk write failed while saving '{dest_path}': {exc}") from exc


def _target_filename(asset: DiscoveredAsset, clipped_geotiff: bool) -> str:
    """Choose a clean deterministic filename inside the acquisition cache directory."""
    if clipped_geotiff:
        return f"{asset.logical_name}.tif"
    parsed_path = Path(urlparse(asset.href).path)
    suffix = parsed_path.suffix if parsed_path.suffix else ".tif"
    return f"{asset.logical_name}{suffix}"


def ingest_asset(
    item_id: str,
    asset: DiscoveredAsset,
    aoi: AOIContext,
    cache_dir: Path,
    credentials: CDSECredentials | None = None,
    buffer_m: float = 250.0,
    force_download: bool = False,
    http_transport: httpx.BaseTransport | None = None,
) -> IngestedAsset:
    """Ingest a single STAC asset into the local cache using the appropriate protocol."""
    item_cache_dir = cache_dir / item_id
    item_cache_dir.mkdir(parents=True, exist_ok=True)

    local_source = _resolve_local_source_path(asset.href)
    parsed = urlparse(asset.href)
    scheme = parsed.scheme.lower()

    if local_source is not None:
        if not local_source.is_file():
            raise IngestionError(
                f"Local raster asset not found for '{item_id}/{asset.logical_name}': {local_source}"
            )
        dest_path = item_cache_dir / _target_filename(asset, clipped_geotiff=False)
        from_cache = dest_path.is_file() and not force_download
        if not from_cache and local_source.resolve() != dest_path.resolve():
            shutil.copy2(local_source, dest_path)
        return _inspect_local_raster(
            local_path=dest_path,
            asset=asset,
            from_cache=from_cache,
            clipped_to_aoi_buffer=False,
        )

    creds = credentials or load_cdse_credentials()

    if scheme == "s3":
        dest_path = item_cache_dir / _target_filename(asset, clipped_geotiff=True)
        if dest_path.is_file() and not force_download:
            return _inspect_local_raster(
                local_path=dest_path,
                asset=asset,
                from_cache=True,
                clipped_to_aoi_buffer=True,
            )

        if not creds.has_s3:
            raise IngestionError(
                f"Asset '{asset.logical_name}' uses an S3 URI ({asset.href}), which requires "
                "CDSE S3 credentials. Set CDSE_S3_ACCESS_KEY and CDSE_S3_SECRET_KEY in your "
                "environment or .env file (generate keys at "
                "https://eodata-s3keysmanager.dataspace.copernicus.eu/)."
            )

        aws_session: Any = None
        try:
            from rasterio.session import AWSSession

            endpoint_host = creds.s3_endpoint_host
            endpoint_url = (
                endpoint_host
                if endpoint_host.startswith(("http://", "https://"))
                else f"https://{endpoint_host}"
            )
            aws_session = AWSSession(
                aws_access_key_id=creds.s3_access_key,
                aws_secret_access_key=creds.s3_secret_key,
                region_name="default",
                endpoint_url=endpoint_url,
            )
            gdal_env = {
                "AWS_VIRTUAL_HOSTING": "FALSE",
                "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
            }
        except ImportError:
            gdal_env = {
                "AWS_ACCESS_KEY_ID": creds.s3_access_key or "",
                "AWS_SECRET_ACCESS_KEY": creds.s3_secret_key or "",
                "AWS_S3_ENDPOINT": creds.s3_endpoint_host,
                "AWS_VIRTUAL_HOSTING": "FALSE",
                "AWS_HTTPS": "YES",
                "AWS_REGION": "default",
                "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
            }

        _extract_aoi_window_geotiff(
            source_uri=asset.href,
            dest_path=dest_path,
            aoi=aoi,
            buffer_m=buffer_m,
            gdal_env=gdal_env,
            aws_session=aws_session,
        )
        return _inspect_local_raster(
            local_path=dest_path,
            asset=asset,
            from_cache=False,
            clipped_to_aoi_buffer=True,
        )

    if scheme in {"http", "https"}:
        dest_path = item_cache_dir / _target_filename(asset, clipped_geotiff=False)
        if dest_path.is_file() and not force_download:
            return _inspect_local_raster(
                local_path=dest_path,
                asset=asset,
                from_cache=True,
                clipped_to_aoi_buffer=False,
            )

        bearer_token: str | None = None
        if "dataspace.copernicus.eu" in parsed.netloc and creds.has_oauth:
            bearer_token = fetch_cdse_oauth_token(creds, transport=http_transport)

        _download_http_asset(
            url=asset.href,
            dest_path=dest_path,
            bearer_token=bearer_token,
            transport=http_transport,
        )
        return _inspect_local_raster(
            local_path=dest_path,
            asset=asset,
            from_cache=False,
            clipped_to_aoi_buffer=False,
        )

    raise IngestionError(
        f"Unsupported URI scheme '{scheme}' for asset '{asset.logical_name}' ({asset.href})."
    )


def ingest_acquisition(
    acquisition: DiscoveredAcquisition,
    aoi: AOIContext,
    cache_dir: Path,
    credentials: CDSECredentials | None = None,
    buffer_m: float = 250.0,
    force_download: bool = False,
    http_transport: httpx.BaseTransport | None = None,
) -> IngestedAcquisition:
    """Ingest all resolved assets for a single discovered acquisition."""
    if acquisition.missing_assets:
        raise IngestionError(
            f"Cannot ingest acquisition '{acquisition.item_id}': "
            f"missing required assets {acquisition.missing_assets}."
        )

    ingested_assets: dict[str, IngestedAsset] = {}
    for logical_name, asset in acquisition.resolved_assets.items():
        ingested_assets[logical_name] = ingest_asset(
            item_id=acquisition.item_id,
            asset=asset,
            aoi=aoi,
            cache_dir=cache_dir,
            credentials=credentials,
            buffer_m=buffer_m,
            force_download=force_download,
            http_transport=http_transport,
        )

    return IngestedAcquisition(
        item_id=acquisition.item_id,
        collection=acquisition.collection,
        datetime_utc=acquisition.datetime_utc,
        platform=acquisition.platform,
        mgrs_tile=acquisition.mgrs_tile,
        processing_baseline=acquisition.processing_baseline,
        cloud_cover_pct=acquisition.cloud_cover_pct,
        sun_elevation_deg=acquisition.sun_elevation_deg,
        sun_azimuth_deg=acquisition.sun_azimuth_deg,
        aoi_coverage_fraction=acquisition.aoi_coverage_fraction,
        assets=ingested_assets,
    )


def ingest_pair(
    pair: PairResolutionResult,
    aoi: AOIContext,
    cache_dir: Path,
    credentials: CDSECredentials | None = None,
    buffer_m: float = 250.0,
    force_download: bool = False,
    http_transport: httpx.BaseTransport | None = None,
) -> IngestedPair:
    """Ingest both before and after acquisitions into a shared local cache directory."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    before = ingest_acquisition(
        acquisition=pair.before.acquisition,
        aoi=aoi,
        cache_dir=cache_dir,
        credentials=credentials,
        buffer_m=buffer_m,
        force_download=force_download,
        http_transport=http_transport,
    )
    after = ingest_acquisition(
        acquisition=pair.after.acquisition,
        aoi=aoi,
        cache_dir=cache_dir,
        credentials=credentials,
        buffer_m=buffer_m,
        force_download=force_download,
        http_transport=http_transport,
    )
    return IngestedPair(before=before, after=after, cache_directory=cache_dir)
