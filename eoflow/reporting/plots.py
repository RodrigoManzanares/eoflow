"""Headless Matplotlib visualizers emitting base64-encoded PNG figures for HTML reports."""

from __future__ import annotations

import base64
import io
import math

import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from shapely.geometry import MultiPolygon, Polygon, shape

from eoflow.analysis.models import CandidatePolygonEvidence, ChangeScreeningResult
from eoflow.processing.aoi import AOIContext
from eoflow.processing.raster import PreprocessedPair, ReferenceGrid


def _figure_to_base64_png(fig: Figure) -> str:
    """Render a Matplotlib Figure to a base64-encoded PNG data URI string."""
    FigureCanvasAgg(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _grid_extent(grid: ReferenceGrid) -> tuple[float, float, float, float]:
    """Return Matplotlib imshow extent (left, right, bottom, top) in projected CRS meters."""
    return (
        grid.bounds.min_x,
        grid.bounds.max_x,
        grid.bounds.min_y,
        grid.bounds.max_y,
    )


def _plot_shapely_outline(
    ax: Axes,
    geom: Polygon | MultiPolygon,
    edgecolor: str,
    linewidth: float = 1.4,
    linestyle: str = "-",
    fill_color: str | None = None,
    fill_alpha: float = 0.15,
) -> None:
    """Draw exterior and interior ring outlines (and optional fill) of a Polygon/MultiPolygon."""
    polygons = [geom] if isinstance(geom, Polygon) else list(geom.geoms)
    for poly in polygons:
        ext_x, ext_y = poly.exterior.xy
        if fill_color is not None:
            ax.fill(ext_x, ext_y, color=fill_color, alpha=fill_alpha)
        ax.plot(ext_x, ext_y, color=edgecolor, linewidth=linewidth, linestyle=linestyle)
        for interior in poly.interiors:
            int_x, int_y = interior.xy
            ax.plot(
                int_x,
                int_y,
                color=edgecolor,
                linewidth=linewidth * 0.8,
                linestyle=linestyle,
            )


def render_aoi_overview_figure(aoi: AOIContext, grid: ReferenceGrid) -> str:
    """Render a geographic overview map of the AOI geometry snapped to the reference grid."""
    fig = Figure(figsize=(8.4, 3.8), dpi=135, constrained_layout=True)
    ax = fig.subplots(1, 1)

    _plot_shapely_outline(
        ax=ax,
        geom=aoi.geometry_projected,
        edgecolor="#0369a1",
        linewidth=1.8,
        fill_color="#38bdf8",
        fill_alpha=0.22,
    )

    cx_proj, cy_proj = aoi.geometry_projected.centroid.x, aoi.geometry_projected.centroid.y
    lon_c, lat_c = aoi.centroid_wgs84
    ax.plot(cx_proj, cy_proj, marker="+", markersize=9, color="#0f172a", markeredgewidth=1.5)
    ax.annotate(
        f"Centroid: {lat_c:.5f}°N, {lon_c:.5f}°E\nArea: {aoi.area_hectares:.2f} ha",
        xy=(cx_proj, cy_proj),
        xytext=(10, 10),
        textcoords="offset points",
        fontsize=8,
        color="#0f172a",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "alpha": 0.9, "lw": 0.7},
    )

    ax.set_xlim(grid.bounds.min_x, grid.bounds.max_x)
    ax.set_ylim(grid.bounds.min_y, grid.bounds.max_y)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.4, color="#94a3b8")
    ax.set_title(
        f"AOI Footprint & Reference Grid ({grid.crs}, {grid.resolution_m} m GSD)",
        fontsize=10,
    )
    ax.set_xlabel(f"Easting ({grid.crs}, m)", fontsize=8.5)
    ax.set_ylabel(f"Northing ({grid.crs}, m)", fontsize=8.5)
    ax.tick_params(labelsize=7.5)

    return _figure_to_base64_png(fig)


def render_overview_comparison_figure(
    aoi: AOIContext,
    preprocessed: PreprocessedPair,
    screening: ChangeScreeningResult,
) -> str:
    """Render a 2x2 overview panel: Before NDVI, After NDVI, Signed ΔNDVI, and Candidate Mask."""
    grid = preprocessed.grid
    extent = _grid_extent(grid)

    fig = Figure(figsize=(12.0, 9.6), dpi=140, constrained_layout=True)
    axes = fig.subplots(2, 2)

    # Panel 1: Before NDVI
    ax_before: Axes = axes[0, 0]
    im_before = ax_before.imshow(
        screening.ndvi_before,
        extent=extent,
        origin="upper",
        cmap="YlGn",
        vmin=-0.1,
        vmax=0.9,
        interpolation="nearest",
    )
    _plot_shapely_outline(ax_before, aoi.geometry_projected, edgecolor="#0f172a", linewidth=1.5)
    ax_before.set_title(f"Before NDVI ({preprocessed.before.datetime_utc_iso[:10]})", fontsize=10)
    ax_before.set_ylabel("Northing (m)", fontsize=8.5)
    ax_before.tick_params(labelsize=7.5)
    fig.colorbar(im_before, ax=ax_before, fraction=0.046, pad=0.03, label="NDVI")

    # Panel 2: After NDVI
    ax_after: Axes = axes[0, 1]
    im_after = ax_after.imshow(
        screening.ndvi_after,
        extent=extent,
        origin="upper",
        cmap="YlGn",
        vmin=-0.1,
        vmax=0.9,
        interpolation="nearest",
    )
    _plot_shapely_outline(ax_after, aoi.geometry_projected, edgecolor="#0f172a", linewidth=1.5)
    ax_after.set_title(f"After NDVI ({preprocessed.after.datetime_utc_iso[:10]})", fontsize=10)
    ax_after.tick_params(labelsize=7.5)
    fig.colorbar(im_after, ax=ax_after, fraction=0.046, pad=0.03, label="NDVI")

    # Panel 3: Signed ΔNDVI
    ax_delta: Axes = axes[1, 0]
    vmax_delta = max(0.5, float(screening.summary.primary_threshold) * 2.5)
    im_delta = ax_delta.imshow(
        screening.delta_ndvi,
        extent=extent,
        origin="upper",
        cmap="RdBu",
        vmin=-vmax_delta,
        vmax=vmax_delta,
        interpolation="nearest",
    )
    _plot_shapely_outline(ax_delta, aoi.geometry_projected, edgecolor="#0f172a", linewidth=1.4)
    for cand in screening.candidates:
        cand_geom = shape(cand.geometry_projected_geojson)
        if isinstance(cand_geom, Polygon | MultiPolygon):
            _plot_shapely_outline(ax_delta, cand_geom, edgecolor="#111827", linewidth=1.1)
    ax_delta.set_title("Signed ΔNDVI (After − Before) & Candidate Outlines", fontsize=10)
    ax_delta.set_xlabel(f"Easting ({grid.crs}, m)", fontsize=8.5)
    ax_delta.set_ylabel("Northing (m)", fontsize=8.5)
    ax_delta.tick_params(labelsize=7.5)
    fig.colorbar(im_delta, ax=ax_delta, fraction=0.046, pad=0.03, label="ΔNDVI")

    # Panel 4: Classified Change Screening Mask (0=unchanged, 1=decrease, 2=increase, 3=masked)
    ax_mask: Axes = axes[1, 1]
    display_class = np.full((grid.height, grid.width), 3, dtype=np.uint8)
    display_class[screening.candidate_mask == 0] = 0
    display_class[screening.candidate_mask == 1] = 1
    display_class[screening.candidate_mask == 2] = 2

    cmap_mask = ListedColormap(["#e2e8f0", "#dc2626", "#16a34a", "#94a3b8"])
    ax_mask.imshow(
        display_class,
        extent=extent,
        origin="upper",
        cmap=cmap_mask,
        vmin=0,
        vmax=3,
        interpolation="nearest",
    )
    _plot_shapely_outline(ax_mask, aoi.geometry_projected, edgecolor="#0f172a", linewidth=1.5)
    for cand in screening.candidates[:15]:
        cx, cy = cand.centroid_projected
        ax_mask.text(
            cx,
            cy,
            cand.candidate_id,
            fontsize=7,
            fontweight="bold",
            color="#0f172a",
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "alpha": 0.82, "lw": 0.5},
        )

    legend_handles = [
        Patch(facecolor="#e2e8f0", edgecolor="#64748b", label="Below threshold (valid)"),
        Patch(facecolor="#dc2626", label="Decrease candidate (ΔNDVI ≤ -τ)"),
        Patch(facecolor="#16a34a", label="Increase candidate (ΔNDVI ≥ +τ)"),
        Patch(facecolor="#94a3b8", label="Masked (Cloud / Shadow / Outside AOI)"),
    ]
    ax_mask.legend(handles=legend_handles, loc="lower right", fontsize=7.2, framealpha=0.92)
    ax_mask.set_title(
        f"Candidate Screening Mask (|ΔNDVI| ≥ {screening.summary.primary_threshold})",
        fontsize=10,
    )
    ax_mask.set_xlabel(f"Easting ({grid.crs}, m)", fontsize=8.5)
    ax_mask.tick_params(labelsize=7.5)

    return _figure_to_base64_png(fig)


def render_distribution_figure(
    preprocessed: PreprocessedPair,
    screening: ChangeScreeningResult,
) -> str:
    """Render side-by-side NDVI and ΔNDVI distribution histograms inside the valid AOI."""
    joint_mask = preprocessed.joint_valid_mask
    b_vals = screening.ndvi_before[joint_mask & np.isfinite(screening.ndvi_before)]
    a_vals = screening.ndvi_after[joint_mask & np.isfinite(screening.ndvi_after)]
    d_vals = screening.delta_ndvi[joint_mask & np.isfinite(screening.delta_ndvi)]

    fig = Figure(figsize=(11.5, 4.0), dpi=140, constrained_layout=True)
    ax1, ax2 = fig.subplots(1, 2)

    bins_ndvi = np.linspace(-0.4, 1.0, 57)
    ax1.hist(
        b_vals,
        bins=bins_ndvi,
        alpha=0.58,
        color="#2563eb",
        label=f"Before (median={screening.comparability.ndvi_before_stats.median:.3f})",
    )
    ax1.hist(
        a_vals,
        bins=bins_ndvi,
        alpha=0.58,
        color="#16a34a",
        label=f"After (median={screening.comparability.ndvi_after_stats.median:.3f})",
    )
    ax1.set_title("AOI Valid Pixel NDVI Distribution", fontsize=10)
    ax1.set_xlabel("NDVI", fontsize=8.5)
    ax1.set_ylabel("Pixel Count", fontsize=8.5)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(fontsize=8)
    ax1.tick_params(labelsize=8)

    tau = screening.summary.primary_threshold
    bins_delta = np.linspace(-1.0, 1.0, 81)
    ax2.hist(d_vals, bins=bins_delta, color="#475569", alpha=0.82, label="Observed ΔNDVI")
    ax2.axvline(0.0, color="#0f172a", linestyle="-", linewidth=1.0, label="Zero change (0.0)")
    ax2.axvline(tau, color="#16a34a", linestyle="--", linewidth=1.4, label=f"+Threshold (+{tau})")
    ax2.axvline(-tau, color="#dc2626", linestyle="--", linewidth=1.4, label=f"−Threshold (−{tau})")
    ax2.set_title("Signed ΔNDVI Distribution & Screening Thresholds", fontsize=10)
    ax2.set_xlabel("ΔNDVI (After − Before)", fontsize=8.5)
    ax2.set_ylabel("Pixel Count", fontsize=8.5)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(fontsize=8)
    ax2.tick_params(labelsize=8)

    return _figure_to_base64_png(fig)


def render_candidate_crop_figure(
    candidate: CandidatePolygonEvidence,
    preprocessed: PreprocessedPair,
    screening: ChangeScreeningResult,
    padding_pixels: int = 8,
) -> str:
    """Render a 1x3 zoomed crop (Before NDVI, After NDVI, ΔNDVI) around a candidate polygon."""
    grid = preprocessed.grid
    res = grid.resolution_m
    pad_m = max(padding_pixels * res, 60.0)

    c_minx = max(grid.bounds.min_x, candidate.bounds_projected.min_x - pad_m)
    c_maxx = min(grid.bounds.max_x, candidate.bounds_projected.max_x + pad_m)
    c_miny = max(grid.bounds.min_y, candidate.bounds_projected.min_y - pad_m)
    c_maxy = min(grid.bounds.max_y, candidate.bounds_projected.max_y + pad_m)

    col_start = max(0, int(math.floor((c_minx - grid.bounds.min_x) / res)))
    col_end = min(grid.width, int(math.ceil((c_maxx - grid.bounds.min_x) / res)))
    row_start = max(0, int(math.floor((grid.bounds.max_y - c_maxy) / res)))
    row_end = min(grid.height, int(math.ceil((grid.bounds.max_y - c_miny) / res)))

    if col_end <= col_start:
        col_end = min(grid.width, col_start + 1)
    if row_end <= row_start:
        row_end = min(grid.height, row_start + 1)

    crop_extent = (
        grid.bounds.min_x + col_start * res,
        grid.bounds.min_x + col_end * res,
        grid.bounds.max_y - row_end * res,
        grid.bounds.max_y - row_start * res,
    )

    b_crop: npt.NDArray[np.float32] = screening.ndvi_before[row_start:row_end, col_start:col_end]
    a_crop: npt.NDArray[np.float32] = screening.ndvi_after[row_start:row_end, col_start:col_end]
    d_crop: npt.NDArray[np.float32] = screening.delta_ndvi[row_start:row_end, col_start:col_end]

    cand_geom = shape(candidate.geometry_projected_geojson)
    outline_color = "#15803d" if candidate.direction.value == "increase" else "#b91c1c"

    fig = Figure(figsize=(9.6, 3.2), dpi=130, constrained_layout=True)
    ax_b, ax_a, ax_d = fig.subplots(1, 3)

    im_b = ax_b.imshow(b_crop, extent=crop_extent, origin="upper", cmap="YlGn", vmin=-0.1, vmax=0.9)
    if isinstance(cand_geom, Polygon | MultiPolygon):
        _plot_shapely_outline(ax_b, cand_geom, edgecolor=outline_color, linewidth=1.6)
    ax_b.set_title("Before NDVI", fontsize=9)
    ax_b.tick_params(labelsize=6.5)
    fig.colorbar(im_b, ax=ax_b, fraction=0.046, pad=0.03)

    im_a = ax_a.imshow(a_crop, extent=crop_extent, origin="upper", cmap="YlGn", vmin=-0.1, vmax=0.9)
    if isinstance(cand_geom, Polygon | MultiPolygon):
        _plot_shapely_outline(ax_a, cand_geom, edgecolor=outline_color, linewidth=1.6)
    ax_a.set_title("After NDVI", fontsize=9)
    ax_a.tick_params(labelsize=6.5)
    fig.colorbar(im_a, ax=ax_a, fraction=0.046, pad=0.03)

    vmax_d = max(0.5, float(screening.summary.primary_threshold) * 2.5)
    im_d = ax_d.imshow(
        d_crop, extent=crop_extent, origin="upper", cmap="RdBu", vmin=-vmax_d, vmax=vmax_d
    )
    if isinstance(cand_geom, Polygon | MultiPolygon):
        _plot_shapely_outline(ax_d, cand_geom, edgecolor="#0f172a", linewidth=1.6)
    ax_d.set_title("Signed ΔNDVI", fontsize=9)
    ax_d.tick_params(labelsize=6.5)
    fig.colorbar(im_d, ax=ax_d, fraction=0.046, pad=0.03)

    return _figure_to_base64_png(fig)
