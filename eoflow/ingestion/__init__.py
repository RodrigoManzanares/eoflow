"""Selective asset ingestion, credential loading, and offline Sentinel-2 fixtures."""

from __future__ import annotations

from eoflow.ingestion.auth import CDSECredentials, fetch_cdse_oauth_token, load_cdse_credentials
from eoflow.ingestion.downloader import ingest_acquisition, ingest_pair
from eoflow.ingestion.fixtures import generate_synthetic_sentinel2_pair
from eoflow.ingestion.models import IngestedAcquisition, IngestedAsset, IngestedPair

__all__ = [
    "CDSECredentials",
    "IngestedAcquisition",
    "IngestedAsset",
    "IngestedPair",
    "fetch_cdse_oauth_token",
    "generate_synthetic_sentinel2_pair",
    "ingest_acquisition",
    "ingest_pair",
    "load_cdse_credentials",
]
