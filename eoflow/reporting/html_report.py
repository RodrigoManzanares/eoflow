"""Self-contained deterministic HTML report generator for EOFlow runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jinja2 import Environment, select_autoescape

from eoflow.analysis.models import ChangeScreeningResult
from eoflow.ingestion.models import IngestedPair
from eoflow.models.config import PipelineConfig
from eoflow.processing.aoi import AOIContext
from eoflow.processing.raster import PreprocessedPair
from eoflow.provenance.models import ProvenanceManifest
from eoflow.quality.models import QAReport
from eoflow.reporting.plots import (
    render_aoi_overview_figure,
    render_candidate_crop_figure,
    render_distribution_figure,
    render_overview_comparison_figure,
)

REPORT_FILENAME = "analysis_report.html"
MAX_CANDIDATE_EVIDENCE_CARDS = 15

_REPORT_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>EOFlow Change Detection &amp; QA Report &mdash; {{ manifest.run_id }}</title>
  <style>
    :root {
      --bg: #f8fafc;
      --card: #ffffff;
      --ink: #0f172a;
      --muted: #475569;
      --border: #cbd5e1;
      --accent: #0369a1;
      --pass-bg: #dcfce7;
      --pass-fg: #166534;
      --warn-bg: #fef3c7;
      --warn-fg: #92400e;
      --fail-bg: #fee2e2;
      --fail-fg: #991b1b;
      --info-bg: #e0f2fe;
      --info-fg: #075985;
      --inc-fg: #15803d;
      --dec-fg: #b91c1c;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.5;
      font-size: 14px;
    }
    header {
      background: #0f172a;
      color: #f8fafc;
      padding: 24px 32px;
      border-bottom: 4px solid var(--accent);
    }
    header h1 { margin: 0 0 6px 0; font-size: 22px; letter-spacing: 0.2px; }
    header .subtitle { color: #cbd5e1; font-size: 13px; margin: 0; }
    .container { max-width: 1260px; margin: 0 auto; padding: 24px; }
    section {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 20px 24px;
      margin-bottom: 20px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    h2 {
      margin: 0 0 14px 0;
      font-size: 17px;
      color: #0f172a;
      border-bottom: 1px solid #e2e8f0;
      padding-bottom: 8px;
    }
    h3 { margin: 14px 0 8px 0; font-size: 15px; color: #1e293b; }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
      gap: 12px;
      margin-bottom: 16px;
    }
    .kpi {
      background: #f1f5f9;
      border: 1px solid #e2e8f0;
      border-radius: 6px;
      padding: 12px 14px;
    }
    .kpi .label {
      font-size: 11px;
      text-transform: uppercase;
      color: var(--muted);
      font-weight: 600;
    }
    .kpi .value { font-size: 18px; font-weight: 700; margin-top: 4px; color: var(--ink); }
    .kpi .sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
    .notice {
      background: #fffbeb;
      border-left: 4px solid #d97706;
      padding: 12px 16px;
      border-radius: 4px;
      color: #78350f;
      margin: 12px 0;
      font-size: 13px;
    }
    .caveat {
      background: #eff6ff;
      border-left: 4px solid var(--accent);
      padding: 12px 16px;
      border-radius: 4px;
      color: #1e3a8a;
      margin: 12px 0;
      font-size: 13px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      margin: 10px 0;
      font-size: 13px;
    }
    th, td {
      border: 1px solid #e2e8f0;
      padding: 8px 10px;
      text-align: left;
      vertical-align: top;
    }
    th { background: #f1f5f9; font-weight: 600; color: #1e293b; }
    tr.highlight-row { background: #f0f9ff; font-weight: 600; }
    .num { text-align: right; font-variant-numeric: tabular-nums; }
    .mono {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px;
      word-break: break-all;
    }
    .badge {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
    }
    .badge-pass { background: var(--pass-bg); color: var(--pass-fg); }
    .badge-warning { background: var(--warn-bg); color: var(--warn-fg); }
    .badge-fail { background: var(--fail-bg); color: var(--fail-fg); }
    .badge-skipped { background: #e2e8f0; color: #334155; }
    .badge-priority { background: var(--info-bg); color: var(--info-fg); }
    .badge-moderate { background: #e2e8f0; color: #334155; }
    .badge-lowconf { background: var(--warn-bg); color: var(--warn-fg); }
    .dir-inc { color: var(--inc-fg); font-weight: 700; }
    .dir-dec { color: var(--dec-fg); font-weight: 700; }
    .figure-box { text-align: center; margin: 12px 0; }
    .figure-box img {
      max-width: 100%;
      height: auto;
      border: 1px solid #e2e8f0;
      border-radius: 6px;
    }
    .figure-caption { font-size: 12px; color: var(--muted); margin-top: 6px; }
    .candidate-card {
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px 16px;
      margin-bottom: 16px;
      background: #fcfdff;
    }
    .candidate-header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 10px;
      gap: 8px;
    }
    pre.config-block {
      background: #0f172a;
      color: #e2e8f0;
      padding: 14px;
      border-radius: 6px;
      overflow-x: auto;
      font-size: 12px;
      line-height: 1.45;
    }
    footer {
      text-align: center;
      color: var(--muted);
      font-size: 12px;
      padding: 16px 0 32px 0;
    }
  </style>
</head>
<body>
  <header>
    <h1>EOFlow &mdash; Earth Observation Change Detection and Quality Assurance Pipeline</h1>
    <p class="subtitle">
      Pipeline: <strong>{{ manifest.pipeline_name }}</strong> &nbsp;|&nbsp;
      Run ID: <span class="mono">{{ manifest.run_id }}</span> &nbsp;|&nbsp;
      Mode: <strong>{{ manifest.execution_mode }}</strong> &nbsp;|&nbsp;
      Generated: {{ manifest.completed_at_utc }}
    </p>
  </header>

  <div class="container">
    <section>
      <h2>1. Executive Summary</h2>
      {% if manifest.pipeline_description %}
      <p>{{ manifest.pipeline_description }}</p>
      {% endif %}
      {% if manifest.execution_mode == "offline-fixture" %}
      <div class="notice">
        <strong>Simulation Mode (<code>offline-fixture</code>):</strong>
        This report was generated from deterministic synthetic Sentinel-2 L2A fixtures to
        verify geometry, cloud masking, spectral differencing, QA gates, and provenance
        tracking offline. Run without <code>--offline</code> using Copernicus Data Space
        Ecosystem (CDSE) credentials to process real satellite acquisitions.
      </div>
      {% endif %}
      <div class="kpi-grid">
        <div class="kpi">
          <div class="label">Geospatial Processing QA</div>
          <div class="value">
            <span class="badge badge-{{ qa_report.overall_status.value | lower }}">
              {{ qa_report.overall_status.value }}
            </span>
          </div>
          <div class="sub">
            {{ qa_report.passed_count }}/{{ qa_report.total_checks }} technical checks passed
            ({{ qa_report.warning_count }} warnings)
          </div>
        </div>
        <div class="kpi">
          <div class="label">Analytical Interpretation</div>
          <div class="value">
            <span class="badge badge-warning">REQUIRES HUMAN VERIFICATION</span>
          </div>
          <div class="sub">
            Technical QA validates data &amp; grid integrity, not land-cover semantics
          </div>
        </div>
        <div class="kpi">
          <div class="label">Candidate Polygons</div>
          <div class="value">{{ summary.total_candidate_polygons }}</div>
          <div class="sub">
            {{ summary.multi_pixel_polygon_count }} multi-pixel
            ({{ summary.priority_review_polygon_count }} priority &ge;5 px) &middot;
            {{ summary.single_pixel_polygon_count }} single-pixel (low conf.)
          </div>
        </div>
        <div class="kpi">
          <div class="label">Candidate Area</div>
          <div class="value">{{ "%.1f"|format(summary.total_candidate_area_m2) }} m&sup2;</div>
          <div class="sub">
            {{ "%.2f"|format(summary.valid_aoi_candidate_pct) }}% valid AOI
            ({{ summary.increase_polygon_count }} inc / {{ summary.decrease_polygon_count }} dec)
          </div>
        </div>
        <div class="kpi">
          <div class="label">Joint Valid Pixels</div>
          <div class="value">{{ "%.1f"|format(preprocessed.joint_valid_fraction * 100) }}%</div>
          <div class="sub">
            {{ summary.joint_valid_pixels }} / {{ summary.aoi_total_pixels }} pixels
          </div>
        </div>
        <div class="kpi">
          <div class="label">Temporal Separation</div>
          <div class="value">{{ "%.1f"|format(comparability.temporal_separation_days) }} d</div>
          <div class="sub">
            AOI median &Delta;NDVI: {{ "%+.4f"|format(comparability.aoi_median_ndvi_shift) }}
          </div>
        </div>
      </div>

      <div class="notice">
        <strong>Interpretive Conclusion &amp; Analytical Scope:</strong>
        The detected changes should be interpreted as <strong>spectral change candidates</strong>
        rather than confirmed land-cover changes.
        {% if comparability.aoi_median_ndvi_shift | abs >= 0.05 %}
        The strong AOI-wide median NDVI
        {{ "decrease" if comparability.aoi_median_ndvi_shift < 0 else "increase" }}
        (from {{ "%.4f"|format(comparability.ndvi_before_stats.median) }} to
        {{ "%.4f"|format(comparability.ndvi_after_stats.median) }},
        {{ "%+.4f"|format(comparability.aoi_median_ndvi_shift) }} over
        {{ "%.1f"|format(comparability.temporal_separation_days) }} days)
        suggests that seasonal, phenological, or agricultural effects (such as harvesting,
        irrigation, or soil moisture) may explain a significant proportion of the detected
        changes.
        {% endif %}
        {% if summary.single_pixel_polygon_count > 0 %}
        Of the {{ summary.total_candidate_polygons }} candidate polygons,
        {{ summary.single_pixel_polygon_count }} are isolated single-pixel detections
        (100 m&sup2;) flagged as <em>low confidence</em>; prioritize the
        {{ summary.multi_pixel_polygon_count }} multi-pixel polygons for analyst verification.
        {% endif %}
      </div>
    </section>

    <section>
      <h2>2. Area of Interest (AOI) Geographic Overview</h2>
      <div class="figure-box">
        <img src="{{ aoi_figure }}" alt="AOI Geographic Overview Map" />
      </div>
      <table>
        <tr>
          <th>AOI Source File</th>
          <td class="mono">{{ aoi.source_path }}</td>
          <th>Target Projected CRS</th>
          <td class="mono">{{ aoi.target_crs }}</td>
        </tr>
        <tr>
          <th>AOI Area</th>
          <td>
            {{ "%.1f"|format(aoi.area_m2) }} m&sup2;
            ({{ "%.2f"|format(aoi.area_hectares) }} ha / {{ "%.4f"|format(aoi.area_km2) }} km&sup2;)
          </td>
          <th>Reference Grid</th>
          <td>
            {{ preprocessed.grid.width }} &times; {{ preprocessed.grid.height }} px
            @ {{ preprocessed.grid.resolution_m }} m
          </td>
        </tr>
        <tr>
          <th>WGS84 Bounds (lon, lat)</th>
          <td class="mono">
            [{{ "%.5f"|format(aoi.bbox_wgs84.min_x) }},
            {{ "%.5f"|format(aoi.bbox_wgs84.min_y) }},
            {{ "%.5f"|format(aoi.bbox_wgs84.max_x) }},
            {{ "%.5f"|format(aoi.bbox_wgs84.max_y) }}]
          </td>
          <th>Projected Bounds (m)</th>
          <td class="mono">
            [{{ "%.1f"|format(aoi.bbox_projected.min_x) }},
            {{ "%.1f"|format(aoi.bbox_projected.min_y) }},
            {{ "%.1f"|format(aoi.bbox_projected.max_x) }},
            {{ "%.1f"|format(aoi.bbox_projected.max_y) }}]
          </td>
        </tr>
      </table>
    </section>

    <section>
      <h2>3. Satellite Acquisition Metadata &amp; Comparability Assessment</h2>
      <table>
        <thead>
          <tr>
            <th>Role</th>
            <th>STAC Item ID</th>
            <th>Acquisition UTC</th>
            <th>Platform / Tile</th>
            <th>Baseline (Offset)</th>
            <th class="num">Cloud %</th>
            <th class="num">AOI Valid %</th>
            <th class="num">Median NDVI</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>BEFORE</strong></td>
            <td class="mono">{{ ingested.before.item_id }}</td>
            <td>
              {{ ingested.before.datetime_utc.strftime("%Y-%m-%d %H:%M:%S UTC") }}
              (DOY {{ comparability.before_day_of_year }})
            </td>
            <td>
              {{ ingested.before.platform or "N/A" }} /
              {{ ingested.before.mgrs_tile or "N/A" }}
            </td>
            <td>
              {{ ingested.before.processing_baseline or "N/A" }}
              ({{ preprocessed.before.radiometric_offset_applied }} DN)
            </td>
            <td class="num">
              {{ "%.1f%%"|format(ingested.before.cloud_cover_pct)
              if ingested.before.cloud_cover_pct is not none else "N/A" }}
            </td>
            <td class="num">
              {{ "%.1f%%"|format(preprocessed.before.mask_stats.valid_fraction * 100) }}
            </td>
            <td class="num">{{ "%.4f"|format(comparability.ndvi_before_stats.median) }}</td>
          </tr>
          <tr>
            <td><strong>AFTER</strong></td>
            <td class="mono">{{ ingested.after.item_id }}</td>
            <td>
              {{ ingested.after.datetime_utc.strftime("%Y-%m-%d %H:%M:%S UTC") }}
              (DOY {{ comparability.after_day_of_year }})
            </td>
            <td>
              {{ ingested.after.platform or "N/A" }} /
              {{ ingested.after.mgrs_tile or "N/A" }}
            </td>
            <td>
              {{ ingested.after.processing_baseline or "N/A" }}
              ({{ preprocessed.after.radiometric_offset_applied }} DN)
            </td>
            <td class="num">
              {{ "%.1f%%"|format(ingested.after.cloud_cover_pct)
              if ingested.after.cloud_cover_pct is not none else "N/A" }}
            </td>
            <td class="num">
              {{ "%.1f%%"|format(preprocessed.after.mask_stats.valid_fraction * 100) }}
            </td>
            <td class="num">{{ "%.4f"|format(comparability.ndvi_after_stats.median) }}</td>
          </tr>
        </tbody>
      </table>

      <h3>Comparability Indicators</h3>
      <ul>
        <li>
          <strong>Temporal separation:</strong>
          {{ "%.2f"|format(comparability.temporal_separation_days) }} days
          (calendar DOY separation: {{ comparability.seasonal_doy_diff_days }} days).
        </li>
        <li>
          <strong>AOI-wide median NDVI shift:</strong>
          {{ "%+.4f"|format(comparability.aoi_median_ndvi_shift) }}
          (Before P10/Med/P90:
          {{ "%.3f"|format(comparability.ndvi_before_stats.p10) }} /
          {{ "%.3f"|format(comparability.ndvi_before_stats.median) }} /
          {{ "%.3f"|format(comparability.ndvi_before_stats.p90) }};
          After P10/Med/P90:
          {{ "%.3f"|format(comparability.ndvi_after_stats.p10) }} /
          {{ "%.3f"|format(comparability.ndvi_after_stats.median) }} /
          {{ "%.3f"|format(comparability.ndvi_after_stats.p90) }}).
        </li>
        {% if comparability.sun_elevation_diff_deg is not none %}
        <li>
          <strong>Solar elevation difference:</strong>
          {{ "%.2f"|format(comparability.sun_elevation_diff_deg) }}&deg;
        </li>
        {% endif %}
      </ul>

      {% if comparability.warnings %}
      <div class="notice">
        <strong>Comparability Warnings:</strong>
        <ul>
          {% for warning in comparability.warnings %}
          <li>{{ warning }}</li>
          {% endfor %}
        </ul>
      </div>
      {% endif %}

      <div class="caveat">{{ comparability.scientific_caveat }}</div>
    </section>

    <section>
      <h2>4. Before/After Spatial Comparison &amp; Spectral Change Maps</h2>
      <div class="figure-box">
        <img src="{{ overview_figure }}" alt="Before/After NDVI and Delta NDVI Comparison" />
        <div class="figure-caption">
          Top: Calibrated, cloud-masked Before and After NDVI inside the AOI.
          Bottom: Signed &Delta;NDVI (After &minus; Before) and filtered candidate mask
          (|&Delta;NDVI| &ge; {{ summary.primary_threshold }},
          area &ge; {{ summary.min_change_area_m2 }} m&sup2;).
        </div>
      </div>

      <div class="figure-box">
        <img src="{{ distribution_figure }}" alt="NDVI and Delta NDVI Histograms" />
        <div class="figure-caption">
          Pixel-level NDVI and signed &Delta;NDVI distributions across jointly unmasked AOI
          pixels (n = {{ summary.joint_valid_pixels }}).
        </div>
      </div>
    </section>

    <section>
      <h2>5. Candidate-Change Statistics &amp; Threshold Sensitivity</h2>
      <table>
        <thead>
          <tr>
            <th>Metric</th>
            <th class="num">Value</th>
            <th>Metric</th>
            <th class="num">Value</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Screening Algorithm</td>
            <td class="num mono">{{ summary.algorithm.value }}</td>
            <td>Primary Threshold (|&Delta;NDVI|)</td>
            <td class="num">{{ summary.primary_threshold }}</td>
          </tr>
          <tr>
            <td>Increase Candidates (&Delta;NDVI &ge; +&tau;)</td>
            <td class="num">
              {{ summary.increase_polygon_count }} polygons
              ({{ "%.1f"|format(summary.increase_area_m2) }} m&sup2;)
            </td>
            <td>Decrease Candidates (&Delta;NDVI &le; &minus;&tau;)</td>
            <td class="num">
              {{ summary.decrease_polygon_count }} polygons
              ({{ "%.1f"|format(summary.decrease_area_m2) }} m&sup2;)
            </td>
          </tr>
          <tr>
            <td>Spatial Support Triage</td>
            <td class="num">
              {{ summary.priority_review_polygon_count }} priority (&ge;5 px) /
              {{ summary.multi_pixel_polygon_count }} multi-pixel /
              {{ summary.single_pixel_polygon_count }} single-pixel
            </td>
            <td>AOI &Delta;NDVI Mean &plusmn; Std</td>
            <td class="num">
              {{ "%+.4f"|format(summary.delta_ndvi_mean) }} &plusmn;
              {{ "%.4f"|format(summary.delta_ndvi_std) }}
            </td>
          </tr>
          <tr>
            <td>AOI &Delta;NDVI Min / Max</td>
            <td class="num">
              {{ "%+.4f"|format(summary.delta_ndvi_min) }} /
              {{ "%+.4f"|format(summary.delta_ndvi_max) }}
            </td>
            <td>Minimum Polygon Area Filter</td>
            <td class="num">{{ "%.1f"|format(summary.min_change_area_m2) }} m&sup2;</td>
          </tr>
        </tbody>
      </table>

      <h3>Threshold Sensitivity Sweep</h3>
      <p>
        Change-screening thresholds are <strong>use-case-dependent empirical parameters</strong>,
        not universal physical constants. The table below illustrates how candidate area and
        polygon count respond across alternative thresholds (minimum polygon area =
        {{ summary.min_change_area_m2 }} m&sup2;):
      </p>
      <table>
        <thead>
          <tr>
            <th class="num">Threshold (|&Delta;NDVI|)</th>
            <th>Role</th>
            <th class="num">Candidate Pixels</th>
            <th class="num">Candidate Area (m&sup2;)</th>
            <th class="num">% Total AOI</th>
            <th class="num">% Valid AOI</th>
            <th class="num">Polygons</th>
          </tr>
        </thead>
        <tbody>
          {% for row in screening.sensitivity %}
          <tr class="{{ 'highlight-row' if row.is_primary else '' }}">
            <td class="num">{{ "%.2f"|format(row.threshold) }}</td>
            <td>{{ "PRIMARY (configured)" if row.is_primary else "Sensitivity reference" }}</td>
            <td class="num">{{ row.candidate_pixels }}</td>
            <td class="num">{{ "%.1f"|format(row.candidate_area_m2) }}</td>
            <td class="num">{{ "%.2f%%"|format(row.aoi_affected_pct) }}</td>
            <td class="num">{{ "%.2f%%"|format(row.valid_aoi_affected_pct) }}</td>
            <td class="num">{{ row.polygon_count }}</td>
          </tr>
          {% endfor %}
        </tbody>
      </table>

      <h3>Candidate Polygon Inventory &amp; Visual Evidence Packages</h3>
      {% if not screening.candidates %}
      <p>
        No contiguous candidate polygons met both |&Delta;NDVI| &ge;
        {{ summary.primary_threshold }} and minimum area &ge;
        {{ summary.min_change_area_m2 }} m&sup2;.
      </p>
      {% else %}
      <p>
        Candidates are sorted in descending order of area so larger multi-pixel patches are
        reviewed first. Isolated single-pixel candidates (1 px, 100 m&sup2; at 10 m GSD) are
        flagged as <strong>Low Confidence (1 px)</strong> because they are highly sensitive to
        co-registration jitter, mixed pixels, and edge noise. Visual evidence crops below are
        rendered for the top {{ candidate_cards | length }} largest candidates.
      </p>
      <table>
        <thead>
          <tr>
            <th>Candidate ID</th>
            <th>Review Priority</th>
            <th>Direction</th>
            <th class="num">Pixels</th>
            <th class="num">Area (m&sup2; / ha)</th>
            <th class="num">Mean &Delta;NDVI</th>
            <th class="num">Min / Max &Delta;NDVI</th>
            <th class="num">NDVI Before &rarr; After</th>
            <th>Centroid (WGS84)</th>
          </tr>
        </thead>
        <tbody>
          {% for cand in screening.candidates %}
          <tr>
            <td class="mono"><strong>{{ cand.candidate_id }}</strong></td>
            <td>
              {% if cand.review_priority.value == "priority_review" %}
              <span class="badge badge-priority">Priority (&ge;5 px)</span>
              {% elif cand.review_priority.value == "moderate_support" %}
              <span class="badge badge-moderate">Moderate (2&ndash;4 px)</span>
              {% else %}
              <span class="badge badge-lowconf">Low conf. (1 px)</span>
              {% endif %}
            </td>
            <td class="{{ 'dir-inc' if cand.direction.value == 'increase' else 'dir-dec' }}">
              {{ cand.direction.value | upper }}
            </td>
            <td class="num">{{ cand.pixel_count }}</td>
            <td class="num">
              {{ "%.1f"|format(cand.area_m2) }} m&sup2;
              ({{ "%.3f"|format(cand.area_hectares) }} ha)
            </td>
            <td class="num">{{ "%+.4f"|format(cand.mean_delta_ndvi) }}</td>
            <td class="num">
              {{ "%+.4f"|format(cand.min_delta_ndvi) }} /
              {{ "%+.4f"|format(cand.max_delta_ndvi) }}
            </td>
            <td class="num">
              {{ "%.3f"|format(cand.mean_ndvi_before) }} &rarr;
              {{ "%.3f"|format(cand.mean_ndvi_after) }}
            </td>
            <td class="mono">
              {{ "%.5f"|format(cand.centroid_wgs84[0]) }},
              {{ "%.5f"|format(cand.centroid_wgs84[1]) }}
            </td>
          </tr>
          {% endfor %}
        </tbody>
      </table>

      {% for card in candidate_cards %}
      <div class="candidate-card">
        <div class="candidate-header">
          <div>
            <strong class="mono">{{ card.candidate.candidate_id }}</strong> &mdash;
            <span>{{ card.candidate.classification_label }}</span>
            (<span class="{{ 'dir-inc' if card.candidate.direction.value == 'increase'
            else 'dir-dec' }}">{{ card.candidate.direction.value | upper }}</span>)
            {% if card.candidate.review_priority.value == "priority_review" %}
            <span class="badge badge-priority">Priority (&ge;5 px)</span>
            {% elif card.candidate.review_priority.value == "moderate_support" %}
            <span class="badge badge-moderate">Moderate (2&ndash;4 px)</span>
            {% else %}
            <span class="badge badge-lowconf">Low conf. (1 px)</span>
            {% endif %}
          </div>
          <div class="mono">
            Pixels: {{ card.candidate.pixel_count }} |
            Area: {{ "%.1f"|format(card.candidate.area_m2) }} m&sup2; |
            Mean &Delta;NDVI: {{ "%+.4f"|format(card.candidate.mean_delta_ndvi) }} |
            Center: {{ "%.5f"|format(card.candidate.centroid_wgs84[1]) }}&deg;N,
            {{ "%.5f"|format(card.candidate.centroid_wgs84[0]) }}&deg;E
          </div>
        </div>
        {% if comparability.warnings %}
        <div class="notice">
          <strong>Relevant Comparability Note:</strong> {{ comparability.warnings[0] }}
        </div>
        {% endif %}
        <div class="figure-box">
          <img
            src="{{ card.crop_figure }}"
            alt="Evidence crop for {{ card.candidate.candidate_id }}"
          />
        </div>
      </div>
      {% endfor %}
      {% endif %}
    </section>

    <section>
      <h2>6. Geospatial Quality Assurance (QA) Results</h2>
      <div class="caveat">
        <strong>Scope of QA Checks:</strong> These {{ qa_report.total_checks }} automated checks
        verify <em>technical and geospatial integrity</em> (CRS/grid alignment, valid-pixel
        fractions, physical reflectance/NDVI bounds, and output artifact consistency). A
        <strong>PASS</strong> status does not confirm semantic land-cover change or threshold
        optimality; analytical interpretation remains subject to human review.
      </div>
      <table>
        <thead>
          <tr>
            <th>Check ID</th>
            <th>Stage</th>
            <th>Status</th>
            <th>Severity</th>
            <th>Description</th>
            <th>Explanation &amp; Remediation</th>
          </tr>
        </thead>
        <tbody>
          {% for check in qa_report.checks %}
          <tr>
            <td class="mono"><strong>{{ check.check_id }}</strong></td>
            <td>{{ check.category.value | upper }}</td>
            <td>
              <span class="badge badge-{{ check.status.value | lower }}">
                {{ check.status.value }}
              </span>
            </td>
            <td>{{ check.severity.value }}</td>
            <td>{{ check.description }}</td>
            <td>
              {{ check.explanation }}
              {% if check.remediation %}
              <br /><em>Suggested remediation: {{ check.remediation }}</em>
              {% endif %}
            </td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </section>

    <section>
      <h2>7. Processing Configuration &amp; Effective Resampling Policy</h2>
      <p>
        Although the YAML configuration exposes a single <code>processing.resampling</code>
        parameter for continuous optical bands, EOFlow enforces separate resampling algorithms
        by data type so categorical cloud-mask classes are never interpolated:
      </p>
      <table>
        <thead>
          <tr>
            <th>Layer Type</th>
            <th>Assets</th>
            <th>Applied Resampling</th>
            <th>Enforcement Rationale</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Continuous Reflectance Bands</strong></td>
            <td class="mono">{{ config.processing.bands | join(", ") }}</td>
            <td class="mono"><strong>{{ preprocessed.resampling_reflectance.value }}</strong></td>
            <td>
              Configured via <code>processing.resampling</code> for continuous surface
              reflectance.
            </td>
          </tr>
          <tr>
            <td><strong>Categorical Cloud Mask (SCL)</strong></td>
            <td class="mono">{{ config.processing.cloud_masking.scl_asset }} (20 m native)</td>
            <td class="mono">
              <strong>{{ preprocessed.resampling_scl.value }}</strong> (enforced)
            </td>
              Strictly hard-coded to nearest-neighbor when aligning 20 m SCL to the
              {{ preprocessed.grid.resolution_m }} m reference grid so integer class IDs are
              preserved without synthetic intermediate classes.
            </td>
          </tr>
          <tr>
            <td><strong>L2A Radiometric Offset</strong></td>
            <td class="mono">BOA_ADD_OFFSET</td>
            <td class="mono">
              Before: {{ preprocessed.before.radiometric_offset_applied }} DN /
              After: {{ preprocessed.after.radiometric_offset_applied }} DN
            </td>
            <td>
              Applied automatically for Sentinel-2 Processing Baseline &ge; 04.00
              (<code>radiometric_offset_correction</code>:
              <code>{{ config.processing.radiometric_offset_correction }}</code>).
            </td>
          </tr>
        </tbody>
      </table>

      <h3>Raw Declarative Configuration (JSON)</h3>
      <pre class="config-block">{{ config_json }}</pre>
    </section>

    <section>
      <h2>8. Data Provenance &amp; Execution Traceability</h2>
      <p>{{ manifest.reproducibility_scope }}</p>
      <table>
        <tr>
          <th>Provenance Schema</th>
          <td class="mono">{{ manifest.schema_version }}</td>
          <th>AOI File SHA-256</th>
          <td class="mono">{{ manifest.aoi.sha256 }}</td>
        </tr>
        <tr>
          <th>Runtime Environment</th>
          <td class="mono">
            EOFlow {{ manifest.environment.eoflow_version }} |
            Python {{ manifest.environment.python_version }} ({{ manifest.environment.platform }})
          </td>
          <th>Native C Libraries</th>
          <td class="mono">
            GDAL {{ manifest.environment.libraries.get("gdal", "N/A") }} |
            PROJ {{ manifest.environment.libraries.get("proj", "N/A") }} |
            GEOS {{ manifest.environment.libraries.get("geos", "N/A") }}
          </td>
        </tr>
      </table>

      <h3>Input Asset Checksums</h3>
      <table>
        <thead>
          <tr>
            <th>Role</th>
            <th>Band / Layer</th>
            <th>Asset Key</th>
            <th>Source URI</th>
            <th>Local SHA-256</th>
          </tr>
        </thead>
        <tbody>
          {% for acq in manifest.acquisitions %}
            {% for logical, meta in acq.selected_assets.items() %}
            <tr>
              <td>{{ acq.role | upper }}</td>
              <td><strong>{{ logical }}</strong></td>
              <td class="mono">{{ meta.asset_key }}</td>
              <td class="mono">{{ meta.source_href }}</td>
              <td class="mono">{{ meta.sha256 }}</td>
            </tr>
            {% endfor %}
          {% endfor %}
        </tbody>
      </table>

      {% if manifest.outputs %}
      <h3>Generated Output Artifact Checksums</h3>
      <table>
        <thead>
          <tr>
            <th>Artifact</th>
            <th>Path</th>
            <th class="num">Size (bytes)</th>
            <th>SHA-256</th>
          </tr>
        </thead>
        <tbody>
          {% for out in manifest.outputs %}
          <tr>
            <td><strong>{{ out.name }}</strong></td>
            <td class="mono">{{ out.path }}</td>
            <td class="num">{{ out.size_bytes }}</td>
            <td class="mono">{{ out.sha256 }}</td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
      {% endif %}
    </section>

    <section>
      <h2>9. Scientific Limitations &amp; Analyst Verification Notes</h2>
      <ul>
        <li>
          <strong>Observed spectral variations vs. semantic events:</strong>
          &Delta;NDVI measures changes in the normalized difference between Near-Infrared (B08)
          and Red (B04) surface reflectance. It cannot distinguish agricultural crop rotation,
          harvesting, irrigation, natural senescence, or moisture shifts from physical
          construction or land-use change.
        </li>
        <li>
          <strong>Spatial resolution and feature detectability:</strong>
          Sentinel-2 optical bands (10 m native GSD) and the Scene Classification Layer mask
          (20 m native GSD, strictly upsampled via nearest-neighbor) constrain the reliable
          geometric delineation of small or narrow features. Actual detectability is not a fixed
          area threshold&mdash;it depends on spectral contrast, feature geometry, sub-pixel
          mixing, and surrounding context. Isolated single-pixel candidates (100 m&sup2;) are
          especially sensitive to co-registration offsets and edge effects and are therefore
          flagged as low-confidence leads.
        </li>
        <li>
          <strong>Residual atmospheric and illumination effects:</strong>
          Although Sentinel-2 L2A provides bottom-of-atmosphere reflectance and SCL masking
          excludes flagged clouds and shadows, thin unmasked cirrus, haze, or solar angle
          differences across dates may still influence pixel values.
        </li>
        <li>
          <strong>Human analyst verification required:</strong>
          All candidate polygons in this report are screening leads intended to prioritize human
          review against high-resolution reference imagery and local domain knowledge.
        </li>
      </ul>
    </section>
  </div>

  <footer>
    Generated deterministically by EOFlow v{{ manifest.environment.eoflow_version }}
    &mdash; Earth Observation Change Detection and Quality Assurance Pipeline.
  </footer>
</body>
</html>
"""


def generate_html_report(
    output_dir: Path,
    config: PipelineConfig,
    aoi: AOIContext,
    ingested: IngestedPair,
    preprocessed: PreprocessedPair,
    screening: ChangeScreeningResult,
    qa_report: QAReport,
    manifest: ProvenanceManifest,
    max_candidate_cards: int = MAX_CANDIDATE_EVIDENCE_CARDS,
) -> Path:
    """Render and write a self-contained HTML analysis report to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / REPORT_FILENAME

    aoi_fig = render_aoi_overview_figure(aoi=aoi, grid=preprocessed.grid)
    overview_fig = render_overview_comparison_figure(
        aoi=aoi,
        preprocessed=preprocessed,
        screening=screening,
    )
    distribution_fig = render_distribution_figure(
        preprocessed=preprocessed,
        screening=screening,
    )

    candidate_cards: list[dict[str, Any]] = []
    for cand in screening.candidates[:max_candidate_cards]:
        crop_fig = render_candidate_crop_figure(
            candidate=cand,
            preprocessed=preprocessed,
            screening=screening,
        )
        candidate_cards.append({"candidate": cand, "crop_figure": crop_fig})

    env = Environment(autoescape=select_autoescape(["html", "xml"]))
    template = env.from_string(_REPORT_TEMPLATE)

    rendered_html = template.render(
        manifest=manifest,
        config=config,
        config_json=json.dumps(config.model_dump(mode="json"), indent=2),
        aoi=aoi,
        ingested=ingested,
        preprocessed=preprocessed,
        screening=screening,
        summary=screening.summary,
        comparability=screening.comparability,
        qa_report=qa_report,
        aoi_figure=aoi_fig,
        overview_figure=overview_fig,
        distribution_figure=distribution_fig,
        candidate_cards=candidate_cards,
    )

    report_path.write_text(rendered_html, encoding="utf-8")
    return report_path
