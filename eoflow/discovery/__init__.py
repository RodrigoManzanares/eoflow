"""STAC discovery and acquisition screening for Sentinel-2 Level-2A imagery."""

from __future__ import annotations

from eoflow.discovery.models import (
    CandidateEvaluation,
    DiscoveredAcquisition,
    DiscoveredAsset,
    DiscoveryReport,
    PairResolutionResult,
)
from eoflow.discovery.stac import (
    CDSEStacClient,
    evaluate_stac_item,
    resolve_configured_pair,
    search_candidate_acquisitions,
)

__all__ = [
    "CDSEStacClient",
    "CandidateEvaluation",
    "DiscoveredAcquisition",
    "DiscoveredAsset",
    "DiscoveryReport",
    "PairResolutionResult",
    "evaluate_stac_item",
    "resolve_configured_pair",
    "search_candidate_acquisitions",
]
