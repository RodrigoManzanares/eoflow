"""Domain exception hierarchy for EOFlow."""

from __future__ import annotations


class EOFlowError(Exception):
    """Base exception for all EOFlow errors."""


class ConfigurationError(EOFlowError):
    """Raised when pipeline configuration or AOI definition is invalid."""


class DiscoveryError(EOFlowError):
    """Raised when STAC catalog discovery or item resolution fails."""


class IngestionError(EOFlowError):
    """Raised when downloading or verifying remote imagery assets fails."""


class ProcessingError(EOFlowError):
    """Raised when raster preprocessing, alignment, or masking fails."""


class AnalysisError(EOFlowError):
    """Raised when spectral index calculation or change screening fails."""


class QualityCheckError(EOFlowError):
    """Raised when one or more critical Geospatial QA checks fail."""
