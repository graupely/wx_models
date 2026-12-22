"""Maps of precipitation type and accumulated precipitation."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure

from wx_models import asos, hrrr, mrms
from wx_models.categories import CATEGORIES, DISPLAY_PRIORITY, dominant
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


def _add_map(fig: Figure, position):
    ax = fig.add_subplot(position, projection=PROJECTION)
    ax.set_extent(EXTENT, crs=PLATE)
    ax.add_feature(cfeature.LAND, facecolor="#f0efe9", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#cde5f0", zorder=0)
    ax.add_feature(cfeature.STATES, linewidth=0.5, edgecolor="#777777", zorder=5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.8, edgecolor="#333333", zorder=5)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=5)
    return ax


def _figure(width: float, height: float) -> Figure:
    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    return fig


def _save(fig: Figure, output: Path, name: str) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / name, dpi=120, bbox_inches="tight")
    return output / name


def plot_ptype(valid: datetime, fxx: int, data: Path, output: Path) -> list[Path]:
    """Map HRRR and ASOS precipitation type, and save the scores next to the map."""
    grid = hrrr.read_ptype(valid, fxx, data)
    stations = asos.read(valid, data)
    scores = verify_grid(grid.flags, GridMatcher(grid.lats, grid.lons), stations)

    fig = _figure(17, 10)
    ax = _add_map(fig, 111)
    ax.pcolormesh(
        grid.lons,
        grid.lats,
        np.ma.masked_equal(dominant(grid.flags), 0),
        cmap=ListedColormap([PTYPE_STYLE[category][0] for category in CATEGORIES]),
        norm=BoundaryNorm(np.arange(0.5, len(CATEGORIES) + 1), len(CATEGORIES)),
        shading="nearest",
        alpha=0.75,
        transform=PLATE,
        zorder=2,
    )
    ax.scatter(
        stations["lon"], stations["lat"], c="#555555", s=6, alpha=0.35, transform=PLATE, zorder=6
    )
    shown = np.array(
        [next((c for c in DISPLAY_PRIORITY if c in types), "") for types in stations["types"]],
        dtype=object,
    )
    for row in scores.itertuples():
        color, marker, size = PTYPE_STYLE[row.category]
        subset = stations[shown == row.category]
        pod, far = (f"{v:.2f}" if np.isfinite(v) else "N/A" for v in (row.pod, row.far))
        ax.scatter(
            subset["lon"],
            subset["lat"],
            c=color,
            marker=marker,
            s=size,
            edgecolors="k",
            linewidths=0.5,
            transform=PLATE,
            zorder=8,
            label=f"{row.category:<14} POD {pod:>4}  FAR {far:>4}  (n={row.tp + row.fn})",
        )
    ax.legend(
        loc="lower left",
        prop={"family": "monospace", "size": 11},
        title="HRRR (filled) and ASOS (markers)",
    )
    run = valid - timedelta(hours=fxx)
    ax.set_title(
        f"Precipitation type, valid {valid:%Y-%m-%d %H} UTC\n"
        f"HRRR F{fxx:02d} from {run:%Y-%m-%d %H} UTC, and ASOS",
        fontsize=13,
        fontweight="bold",
    )
    stem = f"ptype_{valid:%Y%m%d_%H}z_f{fxx:02d}"
    image = _save(fig, output, f"{stem}.png")
    scores.to_csv(output / f"{stem}.csv", index=False)
    return [image, output / f"{stem}.csv"]


def plot_accum(valid: datetime, fxx: int, data: Path, output: Path) -> list[Path]:
    """Map MRMS and HRRR precipitation over the same hours, side by side."""
    run = valid - timedelta(hours=fxx)
    fig = _figure(20, 7.4)
    panels = [
        ("MRMS analysis", mrms.read_accum(valid, fxx, data)),
        (f"HRRR F{fxx:02d} from {run:%Y-%m-%d %H} UTC", hrrr.read_accum(valid, fxx, data)),
    ]
    axes = []
    for position, (title, (lats, lons, precip)) in zip((121, 122), panels, strict=True):
        ax = _add_map(fig, position)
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
        ax.set_title(title, fontsize=13)
        axes.append(ax)
    fig.colorbar(
        mesh,
        ax=axes,
        orientation="horizontal",
        ticks=ACCUM_LEVELS,
        format="%g",
        shrink=0.6,
        aspect=45,
        label="Precipitation (inches)",
    )
    fig.suptitle(
        f"{fxx}-hour precipitation ending {valid:%Y-%m-%d %H} UTC", fontsize=15, fontweight="bold"
    )
    return [_save(fig, output, f"accum_{valid:%Y%m%d_%H}z_f{fxx:02d}.png")]
