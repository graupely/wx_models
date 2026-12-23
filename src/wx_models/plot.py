"""Maps of precipitation type and accumulated precipitation."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from wx_models import asos, models, mrms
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


def _map(title: str):
    fig = Figure(figsize=(9, 6), layout="constrained")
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
    fig.savefig(path, dpi=130)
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


def plot_ptype(model: str, valid: datetime, fxx: int, data: Path, output: Path) -> Path:
    """Map a model's precipitation type.

    If ASOS reports were downloaded, they are drawn on top, and the scores are
    saved as a CSV next to the map.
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
    return _save(fig, output, "accum", source, valid, fxx)
