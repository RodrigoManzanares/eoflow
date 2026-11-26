"""Copernicus Data Space Ecosystem (CDSE) STAC API discovery and asset resolution."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any, Protocol

import pystac
from pystac_client import Client
from pystac_client.exceptions import APIError
from shapely.geometry import mapping, shape

from eoflow.discovery.models import (
    CandidateEvaluation,
    DiscoveredAcquisition,
    DiscoveredAsset,
    DiscoveryReport,
    PairResolutionResult,
)
from eoflow.exceptions import DiscoveryError
from eoflow.models.config import PipelineConfig
from eoflow.processing.aoi import WGS84_EPSG, AOIContext
from eoflow.processing.crs import reproject_geometry


class StacCatalogProtocol(Protocol):
    """Minimal protocol implemented by CDSEStacClient for clean unit-test substitution."""

    def get_item(self, collection_id: str, item_id: str) -> pystac.Item:
        """Retrieve a single STAC item by collection and item ID."""
        ...

    def search_items(
        self,
        collection_id: str,
        intersects_geojson: dict[str, Any],
        datetime_range: str,
        max_items: int = 100,
    ) -> list[pystac.Item]:
        """Search STAC items intersecting an AOI geometry within a datetime interval."""
        ...


class CDSEStacClient:
    """Wrapper around pystac_client.Client for the CDSE STAC v1 API."""

    def __init__(self, catalog_url: str = "https://stac.dataspace.copernicus.eu/v1/") -> None:
        self.catalog_url = catalog_url
        try:
            self._client = Client.open(catalog_url)
        except Exception as exc:
            raise DiscoveryError(
                f"Failed to connect to STAC catalog '{catalog_url}': {exc}"
            ) from exc

    def get_item(self, collection_id: str, item_id: str) -> pystac.Item:
        """Fetch an explicit STAC item from a collection by exact item ID."""
        try:
            search = self._client.search(
                collections=[collection_id],
                ids=[item_id],
                max_items=1,
            )
            items = list(search.items())
            if items:
                return items[0]

            collection = self._client.get_collection(collection_id)
            if collection is not None:
                item = collection.get_item(item_id)
                if item is not None:
                    return item
        except APIError as exc:
            raise DiscoveryError(
                f"STAC API error retrieving item '{item_id}' from '{collection_id}': {exc}"
            ) from exc
        except Exception as exc:
            raise DiscoveryError(
                f"Unexpected error retrieving item '{item_id}' from '{collection_id}': {exc}"
            ) from exc

        raise DiscoveryError(
            f"STAC item '{item_id}' was not found in collection '{collection_id}' "
            f"at '{self.catalog_url}'."
        )

    def search_items(
        self,
        collection_id: str,
        intersects_geojson: dict[str, Any],
        datetime_range: str,
        max_items: int = 100,
    ) -> list[pystac.Item]:
        """Search items intersecting the AOI within an ISO-8601 datetime interval."""
        try:
            search = self._client.search(
                collections=[collection_id],
                intersects=intersects_geojson,
                datetime=datetime_range,
                max_items=max_items,
            )
            return list(search.items())
        except APIError as exc:
            raise DiscoveryError(
                f"STAC search failed on collection '{collection_id}' "
                f"for interval '{datetime_range}': {exc}"
            ) from exc
        except Exception as exc:
            raise DiscoveryError(
                f"Unexpected STAC search error on '{self.catalog_url}': {exc}"
            ) from exc


def _parse_item_datetime(item: pystac.Item) -> datetime:
    """Extract a timezone-aware UTC datetime from a STAC item."""
    if item.datetime is not None:
        dt = item.datetime
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)

    raw_dt = item.properties.get("datetime")
    if isinstance(raw_dt, str) and raw_dt:
        parsed = datetime.fromisoformat(raw_dt.replace("Z", "+00:00"))
        return parsed.astimezone(UTC) if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)

    raise DiscoveryError(f"STAC item '{item.id}' does not contain a valid 'datetime' property.")


def _extract_gsd(asset: pystac.Asset) -> float | None:
    """Extract Ground Sample Distance (meters) from STAC asset metadata if present."""
    raw_gsd = asset.extra_fields.get("gsd")
    if isinstance(raw_gsd, int | float):
        return float(raw_gsd)

    for band_field in ("eo:bands", "bands"):
        bands = asset.extra_fields.get(band_field)
        if isinstance(bands, list) and bands and isinstance(bands[0], dict):
            band_gsd = bands[0].get("gsd")
            if isinstance(band_gsd, int | float):
                return float(band_gsd)
    return None


def _resolve_logical_asset(
    item: pystac.Item,
    logical_name: str,
    target_resolution_m: float,
) -> DiscoveredAsset | None:
    """Resolve a logical band/SCL name against actual STAC item.assets keys."""
    assets = item.assets
    res_tag = f"{int(round(target_resolution_m))}m"

    candidate_keys: list[str] = [logical_name]
    if "_" not in logical_name:
        candidate_keys.extend(
            [
                f"{logical_name}_{res_tag}",
                f"{logical_name}_10m",
                f"{logical_name}_20m",
                f"{logical_name}_60m",
            ]
        )
    elif logical_name == "SCL_20m":
        candidate_keys.extend(["SCL", "SCL_60m"])

    seen: set[str] = set()
    for key in candidate_keys:
        if key in seen:
            continue
        seen.add(key)
        asset = assets.get(key)
        if asset is not None and asset.href:
            return DiscoveredAsset(
                logical_name=logical_name,
                asset_key=key,
                href=asset.href,
                media_type=asset.media_type,
                gsd_m=_extract_gsd(asset),
            )

    # Fallback: match by STAC eo:bands / bands 'name' metadata if asset key uses common names
    for key, asset in assets.items():
        if not asset.href:
            continue
        for band_field in ("eo:bands", "bands"):
            bands = asset.extra_fields.get(band_field)
            if isinstance(bands, list) and any(
                isinstance(b, dict) and str(b.get("name", "")).upper() == logical_name.upper()
                for b in bands
            ):
                return DiscoveredAsset(
                    logical_name=logical_name,
                    asset_key=key,
                    href=asset.href,
                    media_type=asset.media_type,
                    gsd_m=_extract_gsd(asset),
                )

    return None


def _extract_mgrs_tile(properties: dict[str, Any]) -> str | None:
    """Extract Sentinel-2 MGRS tile identifier from STAC item properties."""
    mgrs = properties.get("s2:mgrs_tile")
    if isinstance(mgrs, str) and mgrs:
        return mgrs
    grid_code = properties.get("grid:code")
    if isinstance(grid_code, str) and grid_code:
        return grid_code.removeprefix("MGRS-")
    return None


def _extract_processing_baseline(item_id: str, properties: dict[str, Any]) -> str | None:
    """Extract Sentinel-2 Processing Baseline (e.g. '05.11') from STAC properties or item ID."""
    for key in ("s2:processing_baseline", "processing:version"):
        raw = properties.get(key)
        if raw is not None:
            text = str(raw).strip()
            if re.fullmatch(r"\d{4}", text):
                return f"{text[:2]}.{text[2:]}"
            if text:
                return text

    match = re.search(r"_N(\d{2})(\d{2})(?:_|$)", item_id)
    if match:
        return f"{match.group(1)}.{match.group(2)}"
    return None


def _float_prop(properties: dict[str, Any], key: str) -> float | None:
    value = properties.get(key)
    return float(value) if isinstance(value, int | float) else None


def _str_prop(properties: dict[str, Any], key: str) -> str | None:
    value = properties.get(key)
    return str(value) if value is not None else None


def inspect_stac_item(
    item: pystac.Item,
    aoi: AOIContext,
    required_bands: list[str],
    scl_asset: str | None,
    target_resolution_m: float,
) -> DiscoveredAcquisition:
    """Extract metadata, spatial AOI coverage, and resolved assets from a STAC item."""
    if item.geometry is None:
        raise DiscoveryError(f"STAC item '{item.id}' has null geometry.")

    footprint_wgs84 = shape(item.geometry)
    footprint_proj = reproject_geometry(footprint_wgs84, WGS84_EPSG, aoi.target_crs)

    aoi_intersects = bool(footprint_proj.intersects(aoi.geometry_projected))
    if aoi_intersects and aoi.area_m2 > 0.0:
        intersection_area = float(footprint_proj.intersection(aoi.geometry_projected).area)
        coverage = min(1.0, max(0.0, intersection_area / aoi.area_m2))
    else:
        coverage = 0.0

    requested_logical = list(required_bands)
    if scl_asset and scl_asset not in requested_logical:
        requested_logical.append(scl_asset)

    resolved: dict[str, DiscoveredAsset] = {}
    missing: list[str] = []
    for logical_name in requested_logical:
        asset_info = _resolve_logical_asset(item, logical_name, target_resolution_m)
        if asset_info is None:
            missing.append(logical_name)
        else:
            resolved[logical_name] = asset_info

    props = item.properties
    return DiscoveredAcquisition(
        item_id=item.id,
        collection=item.collection_id or "unknown",
        datetime_utc=_parse_item_datetime(item),
        platform=_str_prop(props, "platform"),
        constellation=_str_prop(props, "constellation"),
        mgrs_tile=_extract_mgrs_tile(props),
        processing_baseline=_extract_processing_baseline(item.id, props),
        cloud_cover_pct=_float_prop(props, "eo:cloud_cover"),
        sun_elevation_deg=_float_prop(props, "view:sun_elevation"),
        sun_azimuth_deg=_float_prop(props, "view:sun_azimuth"),
        aoi_intersects=aoi_intersects,
        aoi_coverage_fraction=coverage,
        resolved_assets=resolved,
        missing_assets=missing,
        available_asset_keys=sorted(item.assets.keys()),
    )


def evaluate_stac_item(
    item: pystac.Item,
    aoi: AOIContext,
    config: PipelineConfig,
) -> CandidateEvaluation:
    """Evaluate a STAC item against AOI coverage, cloud cover, and required assets."""
    scl_asset = (
        config.processing.cloud_masking.scl_asset
        if config.processing.cloud_masking.enabled
        else None
    )
    acquisition = inspect_stac_item(
        item=item,
        aoi=aoi,
        required_bands=config.processing.bands,
        scl_asset=scl_asset,
        target_resolution_m=config.processing.target_resolution,
    )

    rejection_reasons: list[str] = []
    acceptance_notes: list[str] = []

    min_cov = config.quality.min_aoi_coverage_fraction
    if not acquisition.aoi_intersects or acquisition.aoi_coverage_fraction < min_cov:
        rejection_reasons.append(
            f"AOI coverage {acquisition.aoi_coverage_fraction * 100:.1f}% is below "
            f"required threshold {min_cov * 100:.1f}%."
        )
    else:
        acceptance_notes.append(f"AOI coverage {acquisition.aoi_coverage_fraction * 100:.1f}%")

    max_cloud = config.source.max_cloud_cover_pct
    if acquisition.cloud_cover_pct is None:
        rejection_reasons.append("Missing 'eo:cloud_cover' metadata property.")
    elif acquisition.cloud_cover_pct > max_cloud:
        rejection_reasons.append(
            f"Scene cloud cover {acquisition.cloud_cover_pct:.1f}% exceeds "
            f"configured maximum {max_cloud:.1f}%."
        )
    else:
        acceptance_notes.append(f"scene cloud cover {acquisition.cloud_cover_pct:.1f}%")

    if acquisition.missing_assets:
        rejection_reasons.append(
            f"Missing required assets {acquisition.missing_assets} "
            f"(available keys: {acquisition.available_asset_keys})."
        )
    else:
        mapped = [
            f"{logical}->{asset.asset_key}"
            for logical, asset in acquisition.resolved_assets.items()
        ]
        acceptance_notes.append(f"assets resolved ({', '.join(mapped)})")

    if rejection_reasons:
        return CandidateEvaluation(
            acquisition=acquisition,
            selected=False,
            reasons=[f"REJECTED: {reason}" for reason in rejection_reasons],
        )

    return CandidateEvaluation(
        acquisition=acquisition,
        selected=True,
        reasons=[f"SELECTED: {'; '.join(acceptance_notes)}."],
    )


def resolve_configured_pair(
    config: PipelineConfig,
    aoi: AOIContext,
    client: StacCatalogProtocol | None = None,
) -> PairResolutionResult:
    """Resolve and validate the explicitly configured before/after STAC item pair."""
    stac = client or CDSEStacClient(config.source.catalog)
    collection = config.source.collection

    before_item = stac.get_item(collection, config.acquisitions.before.item_id)
    after_item = stac.get_item(collection, config.acquisitions.after.item_id)

    before_eval = evaluate_stac_item(before_item, aoi, config)
    after_eval = evaluate_stac_item(after_item, aoi, config)

    return PairResolutionResult(
        catalog_url=config.source.catalog,
        collection=collection,
        before=before_eval,
        after=after_eval,
    )


def search_candidate_acquisitions(
    config: PipelineConfig,
    aoi: AOIContext,
    start_date: str,
    end_date: str,
    client: StacCatalogProtocol | None = None,
    max_items: int = 50,
) -> DiscoveryReport:
    """Search STAC catalog over a date range and explain selection/rejection per scene."""
    stac = client or CDSEStacClient(config.source.catalog)
    datetime_interval = f"{start_date}T00:00:00Z/{end_date}T23:59:59Z"

    items = stac.search_items(
        collection_id=config.source.collection,
        intersects_geojson=mapping(aoi.geometry_wgs84),
        datetime_range=datetime_interval,
        max_items=max_items,
    )

    evaluations = [evaluate_stac_item(item, aoi, config) for item in items]
    evaluations.sort(key=lambda ev: ev.acquisition.datetime_utc)

    selected_count = sum(1 for ev in evaluations if ev.selected)
    rejected_count = len(evaluations) - selected_count

    return DiscoveryReport(
        catalog_url=config.source.catalog,
        collection=config.source.collection,
        start_date=start_date,
        end_date=end_date,
        max_cloud_cover_pct=config.source.max_cloud_cover_pct,
        min_aoi_coverage_fraction=config.quality.min_aoi_coverage_fraction,
        total_found=len(evaluations),
        selected_count=selected_count,
        rejected_count=rejected_count,
        candidates=evaluations,
    )
