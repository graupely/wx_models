"""Map forecast precipitation type with station reports on top."""

from __future__ import annotations

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure

from wx_models.io.hrrr import PtypeGrid
from wx_models.ptype.categories import CATEGORIES, DISPLAY_PRIORITY, dominant

EXTENT = (-123, -70, 24, 50)
# Category -> (colour, marker, size)
STYLE = {
    "Rain": ("#1f78b4", "o", 60),
    "Snow": ("#a6cee3", "*", 110),
    "Freezing Rain": ("#e31a1c", "D", 65),
    "Ice Pellets": ("#ff7f00", "^", 65),
}


def plot_ptype(
    grid: PtypeGrid, stations: pd.DataFrame, scores: pd.DataFrame, title: str, path: Path
) -> Path:
    """Save one map. Where several types coincide, the highest priority one is drawn."""
    plate = ccrs.PlateCarree()
    fig = Figure(figsize=(17, 10))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(projection=ccrs.LambertConformal(-96, 39))
    ax.set_extent(EXTENT, crs=plate)
    ax.add_feature(cfeature.LAND, facecolor="#f0efe9", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#cde5f0", zorder=0)
    ax.add_feature(cfeature.STATES, linewidth=0.5, edgecolor="#777777", zorder=5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.8, edgecolor="#333333", zorder=5)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=5)

    codes = dominant(grid.flags)
    ax.pcolormesh(
        grid.lons,
        grid.lats,
        np.ma.masked_equal(codes, 0),
        cmap=ListedColormap([STYLE[category][0] for category in CATEGORIES]),
        norm=BoundaryNorm(np.arange(0.5, len(CATEGORIES) + 1), len(CATEGORIES)),
        shading="nearest",
        alpha=0.75,
        transform=plate,
        zorder=2,
    )

    ax.scatter(stations["lon"], stations["lat"], c="#555555", s=6, alpha=0.35,
               transform=plate, zorder=6)
    shown = np.array(
        [next((c for c in DISPLAY_PRIORITY if c in types), "") for types in stations["types"]],
        dtype=object,
    )
    for row in scores.itertuples():
        color, marker, size = STYLE[row.category]
        subset = stations[shown == row.category]
        pod, far = (f"{v:.2f}" if np.isfinite(v) else "N/A" for v in (row.pod, row.far))
        ax.scatter(subset["lon"], subset["lat"], c=color, marker=marker, s=size,
                   edgecolors="k", linewidths=0.5, transform=plate, zorder=8,
                   label=f"{row.category:<14} POD {pod:>4}  FAR {far:>4}  (n={row.tp + row.fn})")
    ax.legend(loc="lower left", prop={"family": "monospace", "size": 11},
              title="Forecast (filled) and ASOS (markers)")
    ax.set_title(title, fontsize=13, fontweight="bold")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    return path
