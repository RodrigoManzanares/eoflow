"""Data models for structured Geospatial Quality Assurance (QA) results."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from eoflow.models.common import QASeverity, QAStatus


class QACategory(StrEnum):
    """Pipeline lifecycle stage evaluated by a Geospatial QA check."""

    INPUT = "input"
    PROCESSING = "processing"
    OUTPUT = "output"


class QACheckResult(BaseModel):
    """Structured audit outcome for a single Geospatial QA check."""

    model_config = ConfigDict(frozen=True)

    check_id: str
    category: QACategory
    description: str
    status: QAStatus
    severity: QASeverity
    measurements: dict[str, Any] = Field(default_factory=dict)
    explanation: str
    remediation: str | None = None


class QAReport(BaseModel):
    """Aggregated Geospatial QA report across input, processing, and output stages."""

    model_config = ConfigDict(frozen=True)

    checks: list[QACheckResult] = Field(default_factory=list)
    total_checks: int = Field(ge=0)
    passed_count: int = Field(ge=0)
    warning_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    skipped_count: int = Field(ge=0)
    critical_failure_count: int = Field(ge=0)
    overall_status: QAStatus

    @property
    def has_critical_failures(self) -> bool:
        """Return True if at least one CRITICAL severity check failed."""
        return self.critical_failure_count > 0
