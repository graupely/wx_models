"""Maps of precipitation type and accumulated precipitation."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.patheffects as effects
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.image import imsave
from matplotlib.patches import Patch

from wx_models import asos, models, mrms, wpc
from wx_models.categories import CATEGORIES, DISPLAY_PRIORITY, dominant
from wx_models.models import MODELS
from wx_models.verify import GridMatcher, verify_grid

EXTENT = (-123, -70, 24, 50)
PLATE = ccrs.PlateCarree()
PROJECTION = ccrs.LambertConformal(-96, 39)

# Category -> (colour, marker, size)
PTYPE_STYLE = {
    "Rain": ("#1f78b4", "o", 60),
    "Snow": ("#a6cee3", "*", 110),
    "Freezing Rain": ("#e31a1c", "D", 65),
    "Ice Pellets": ("#ff7f00", "^", 65),
}
# NWS precipitation scale, inches. The last colour is for amounts above the last level.
ACCUM_LEVELS = [0.01, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 20]
ACCUM_COLORS = [
    "#c0e8ff", "#78c8ff", "#3090e0", "#1464b4", "#00c800", "#00a000", "#009600", "#006400",
    "#f0e800", "#e0c800", "#e09600", "#c06400", "#e00000", "#b40000", "#780000", "#e87dfc",
]  # fmt: skip
# Field -> (contour levels, colour, line style, width)
PRESSURE_LINES = {"pressure": (np.arange(900, 1100, 4), "#555555", "solid", 0.8)}
FREEZING_LINES = {"2 m": ([0], "#00802b", "solid", 1.4), "850 mb": ([0], "#d0108c", "dashed", 1.4)}
HALO = [effects.withStroke(linewidth=2.5, foreground="white")]


def _map(title: str):
    fig = Figure(figsize=(9, 6), dpi=130, layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(projection=PROJECTION)
    ax.set_extent(EXTENT, crs=PLATE)
    # Neutral land and sea, so light blue snow and light amounts stand out.
    ax.add_feature(cfeature.LAND, facecolor="#f7f5f0", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#e4e4e4", zorder=0)
    ax.add_feature(cfeature.STATES, linewidth=0.4, edgecolor="#777777", zorder=5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.6, edgecolor="#333333", zorder=5)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6, zorder=5)
    ax.set_title(title, fontsize=13, fontweight="bold")
    return fig, ax


def _save(fig: Figure, output: Path, product: str, source: str, valid: datetime, fxx: int) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{product}_{source}_{valid:%Y%m%d_%H}z_f{fxx:03d}.png"
    fig.savefig(path)
    return path


def _forecast(model: str, valid: datetime, fxx: int) -> str:
    run = valid - timedelta(hours=fxx)
    return f"{MODELS[model].name} {fxx}-hour forecast from {run:%b %d %H} UTC"


def _draw_stations(ax, stations: pd.DataFrame) -> None:
    ax.scatter(
        stations["lon"], stations["lat"], c="#555555", s=3, alpha=0.35, transform=PLATE, zorder=6
    )
    for category in reversed(DISPLAY_PRIORITY):
        color, marker, size = PTYPE_STYLE[category]
        reported = np.array([category in types for types in stations["types"]], dtype=bool)
        subset = stations[reported]
        ax.scatter(
            subset["lon"],
            subset["lat"],
            c=color,
            marker=marker,
            s=size / 2,
            edgecolors="k",
            linewidths=0.5,
            transform=PLATE,
            zorder=8,
        )


def _save_overlay(fig: Figure, base: Path, name: str, draw: Callable) -> None:
    """Save what *draw* adds to a map as a see-through image that fits over the map."""
    ax = fig.axes[0]
    fig.set_layout_engine("none")  # keep the map where it is in the image
    fig.patch.set_alpha(0)
    for other in fig.axes[1:]:
        other.set_visible(False)
    legend = ax.get_legend()
    box = legend.get_window_extent() if legend else None
    for artist in ax.get_children():
        artist.set_visible(False)
    draw(ax)
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba()).copy()
    if box:  # leave the legend readable
        height = pixels.shape[0]
        rows = slice(max(0, int(height - box.y1)), int(np.ceil(height - box.y0)))
        pixels[rows, int(box.x0) : int(np.ceil(box.x1))] = 0
    imsave(base.with_name(f"{base.stem}_{name}.png"), pixels)


def _draw_lines(ax, lats, lons, fields: dict[str, np.ndarray], lines: dict) -> None:
    x, y, _ = np.moveaxis(PROJECTION.transform_points(PLATE, lons, lats), -1, 0)
    for name, (levels, color, style, width) in lines.items():
        contours = ax.contour(
            x, y, fields[name], levels=levels, colors=color, linestyles=style, linewidths=width
        )
        contours.set_path_effects(HALO)
        if len(levels) > 1:
            for label in ax.clabel(contours, fmt="%d", fontsize=8):
                label.set_path_effects(HALO)


def _draw_fronts(ax, analysis: pd.DataFrame, when: datetime) -> None:
    from metpy.plots import ColdFront, OccludedFront, StationaryFront, WarmFront

    west, east, south, north = ax.get_extent()
    styles = {
        "COLD": {"color": "#0000ff", "path_effects": [ColdFront(size=5, spacing=1.5)]},
        "WARM": {"color": "#e00000", "path_effects": [WarmFront(size=5, spacing=1.5)]},
        "OCFNT": {"color": "#8000c0", "path_effects": [OccludedFront(size=5, spacing=1.5)]},
        "STNRY": {"path_effects": [StationaryFront(size=5, spacing=1.5)]},
        "TROF": {"color": "#a05000", "linestyle": "dashed", "linewidth": 1.5},
    }
    for row in analysis.itertuples():
        points = PROJECTION.transform_points(PLATE, *np.array(row.geometry.coords).T)[:, :2]
        if row.feature in styles:
            ax.plot(*points.T, color="white", linewidth=4, alpha=0.8)
            ax.plot(*points.T, **{"linewidth": 2, **styles[row.feature]})
        elif row.feature in ("HIGH", "LOW"):
            x, y = points[0]
            if not (west < x < east and south < y < north):
                continue
            color = "#0000ff" if row.feature == "HIGH" else "#e00000"
            text = {"color": color, "ha": "center", "fontweight": "bold", "path_effects": HALO}
            ax.text(x, y, row.feature[0], fontsize=17, va="center", clip_on=True, **text)
            ax.annotate(f"{row.strength:.0f}", (x, y), (0, -10), textcoords="offset points",
                        fontsize=8, va="top", annotation_clip=True, **text)  # fmt: skip
    ax.set_extent((west, east, south, north), crs=PROJECTION)
    ax.text(0.99, 0.02, f"Fronts: WPC analysis, {when:%b %d %H} UTC", transform=ax.transAxes,
            ha="right", fontsize=9, path_effects=HALO)  # fmt: skip


def _save_fronts(fig: Figure, base: Path, valid: datetime, data: Path) -> None:
    if wpc.available(valid, data):
        analysis, when = wpc.read(valid, data), wpc.analysis_time(valid)
        _save_overlay(fig, base, "fronts", lambda ax: _draw_fronts(ax, analysis, when))


def plot_ptype(model: str, valid: datetime, fxx: int, data: Path, output: Path) -> Path:
    """Map a model's precipitation type.

    If ASOS reports were downloaded, they are drawn on top, and the scores are
    saved as a CSV next to the map. Pressure, freezing lines and fronts are saved as
    separate see-through images, for the viewer to put on top.
    """
    lats, lons, flags = models.read_ptype(model, valid, fxx, data)
    fig, ax = _map(
        f"Precipitation type, {valid:%b %d %Y %H} UTC\n{_forecast(model, valid, fxx)}"
    )
    ax.pcolormesh(
        lons,
        lats,
        np.ma.masked_equal(dominant(flags), 0),
        cmap=ListedColormap([PTYPE_STYLE[category][0] for category in CATEGORIES]),
        norm=BoundaryNorm(np.arange(0.5, len(CATEGORIES) + 1), len(CATEGORIES)),
        shading="nearest",
        transform=PLATE,
        zorder=2,
    )
    labels = {category: category for category in CATEGORIES}
    scores = None
    if asos.available(valid, data):
        stations = asos.read(valid, data)
        scores = verify_grid(flags, GridMatcher(lats, lons, MODELS[model].match_km), stations)
        _draw_stations(ax, stations)
        for row in scores.itertuples():
            pod, far = (f"{v:.2f}" if np.isfinite(v) else "N/A" for v in (row.pod, row.far))
            labels[row.category] += f": POD {pod}, FAR {far}, n={row.tp + row.fn}"
    ax.legend(
        handles=[Patch(color=PTYPE_STYLE[c][0], label=label) for c, label in labels.items()],
        loc="lower left",
        fontsize=9,
        title="Model" if scores is None else "Model (filled) and ASOS (markers)",
    ).set_zorder(10)
    path = _save(fig, output, "ptype", model, valid, fxx)
    if scores is not None:
        scores.to_csv(path.with_suffix(".csv"), index=False)
    if models.has_weather(model, valid, fxx, data):
        weather = models.read_weather(model, valid, fxx, data)
        for name, lines in (("pressure", PRESSURE_LINES), ("freezing", FREEZING_LINES)):
            _save_overlay(fig, path, name, lambda ax, lines=lines: _draw_lines(ax, *weather, lines))
    _save_fronts(fig, path, valid, data)
    return path


def plot_accum(source: str, valid: datetime, fxx: int, data: Path, output: Path) -> Path:
    """Map precipitation over the *fxx* hours before *valid*, from a model or MRMS."""
    if source == "mrms":
        lats, lons, precip = mrms.read_accum(valid, fxx, data)
        subtitle = "MRMS analysis"
    else:
        lats, lons, precip = models.read_accum(source, valid, fxx, data)
        subtitle = _forecast(source, valid, fxx)
    fig, ax = _map(f"{fxx}-hour precipitation to {valid:%b %d %Y %H} UTC\n{subtitle}")
    mesh = ax.pcolormesh(
        lons,
        lats,
        np.ma.masked_less(np.ma.masked_invalid(precip), ACCUM_LEVELS[0]),
        cmap=ListedColormap(ACCUM_COLORS),
        norm=BoundaryNorm(ACCUM_LEVELS, len(ACCUM_COLORS), extend="max"),
        shading="nearest",
        transform=PLATE,
        zorder=2,
    )
    colorbar = fig.colorbar(
        mesh,
        ax=ax,
        orientation="horizontal",
        ticks=ACCUM_LEVELS,
        format="%g",
        aspect=45,
        label="Precipitation (inches)",
    )
    colorbar.ax.tick_params(labelsize=9)
    path = _save(fig, output, "accum", source, valid, fxx)
    _save_fronts(fig, path, valid, data)
    return path
