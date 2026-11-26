"""Self-contained HTML reporting and visual evidence generation for EOFlow."""

from __future__ import annotations

from eoflow.reporting.html_report import REPORT_FILENAME, generate_html_report
from eoflow.reporting.plots import (
    render_aoi_overview_figure,
    render_candidate_crop_figure,
    render_distribution_figure,
    render_overview_comparison_figure,
)

__all__ = [
    "REPORT_FILENAME",
    "generate_html_report",
    "render_aoi_overview_figure",
    "render_candidate_crop_figure",
    "render_distribution_figure",
    "render_overview_comparison_figure",
]
