"""Maps of precipitation type and accumulated precipitation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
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

from wx_models import asos, models, mrms, satellite, wpc
from wx_models.categories import CATEGORIES, DISPLAY_PRIORITY, dominant
from wx_models.clock import label
from wx_models.models import MODELS
from wx_models.verify import GridMatcher, verify_grid

PLATE = ccrs.PlateCarree()


@dataclass(frozen=True)
class Region:
    extent: tuple[float, float, float, float]  # west, east, south, north
    projection: ccrs.Projection
    pressure_step: int = 4
    marker_scale: float = 0.5
    state_width: float = 0.4
    counties: bool = False
    cities: tuple[tuple[str, float, float], ...] = ()


REGIONS = {
    "us": Region((-123, -70, 24, 50), ccrs.LambertConformal(-96, 39)),
    "colorado": Region(
        (-109.9, -101.2, 36.7, 41.3),
        ccrs.LambertConformal(-105.55, 39),
        pressure_step=2,
        marker_scale=1.3,
        state_width=1.4,
        counties=True,
        cities=(
            ("Fort Collins", 40.585, -105.084),
            ("Longmont", 40.167, -105.102),
            ("Denver", 39.739, -104.990),
            ("Colorado Springs", 38.834, -104.821),
            ("Pueblo", 38.254, -104.609),
            ("Grand Junction", 39.064, -108.551),
            ("Durango", 37.275, -107.880),
            ("Alamosa", 37.469, -105.870),
            ("Steamboat Springs", 40.485, -106.832),
            ("Lamar", 38.087, -102.620),
        ),
    ),
}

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
FREEZING_LINES = {"2 m": ([0], "#00802b", "solid", 1.4), "850 mb": ([0], "#d0108c", "dashed", 1.4)}
# Clouds go from faint to white between these temperatures in Celsius, over darker ground.
CLOUD_RANGE = (10, -50)
CLOUD_STEPS = 14
GROUND_SHADE = np.array([0.16, 0.19, 0.24, 0.62])  # red, green, blue, opacity
HALO = [effects.withStroke(linewidth=2.5, foreground="white")]


def _map(title: str, region: Region):
    fig = Figure(figsize=(9, 6), dpi=130, layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(projection=region.projection)
    ax.set_extent(region.extent, crs=PLATE)
    # Neutral land and sea, so light blue snow and light amounts stand out.
    ax.add_feature(cfeature.LAND, facecolor="#f7f5f0", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#e4e4e4", zorder=0)
    _draw_places(ax, region)
    ax.set_title(title, fontsize=13, fontweight="bold")
    return fig, ax


def _draw_places(ax, region: Region) -> None:
    ax.add_feature(cfeature.STATES, linewidth=region.state_width, edgecolor="#777777", zorder=5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.6, edgecolor="#333333", zorder=5)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6, zorder=5)
    if region.counties:
        counties = cfeature.NaturalEarthFeature("cultural", "admin_2_counties", "10m")
        ax.add_feature(counties, linewidth=0.4, edgecolor="#999999", facecolor="none", zorder=4)
    for name, lat, lon in region.cities:
        ax.plot(lon, lat, "s", color="black", markersize=3, transform=PLATE, zorder=9)
        ax.annotate(name, region.projection.transform_point(lon, lat, PLATE), (4, 3),
                    textcoords="offset points", fontsize=8, path_effects=HALO, zorder=9)  # fmt: skip


def _crop(region: Region, lats: np.ndarray, lons: np.ndarray, *fields: np.ndarray) -> list:
    """Cut 2-D arrays to the part of the grid that a map shows, and a little more."""
    # The corners of a wide map reach well outside its longitudes and latitudes.
    margin = 1 if region.counties else 20
    west, east, south, north = region.extent
    inside = (
        (lats > south - margin)
        & (lats < north + margin)
        & (lons > west - margin)
        & (lons < east + margin)
    )
    window = tuple(
        slice(line.min(), line.max() + 1)
        for line in (np.flatnonzero(inside.any(axis=axis)) for axis in (1, 0))
    )
    return [array[window] for array in (lats, lons, *fields)]


def map_path(
    output: Path, product: str, source: str, valid: datetime, fxx: int, region: str
) -> Path:
    suffix = "" if region == "us" else f"_{region}"
    return output / f"{product}_{source}_{valid:%Y%m%d_%H}z_f{fxx:03d}{suffix}.png"


def _save(fig: Figure, output: Path, *names) -> Path:
    path = map_path(output, *names)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path


def _forecast(model: str, valid: datetime, fxx: int) -> str:
    run = valid - timedelta(hours=fxx)
    return f"{MODELS[model].name} {fxx}-hour forecast from the {run:%H} UTC {run:%b} {run.day} run"


def _draw_stations(ax, stations: pd.DataFrame, scale: float) -> None:
    ax.scatter(
        stations["lon"],
        stations["lat"],
        c="#555555",
        s=6 * scale,
        alpha=0.35,
        transform=PLATE,
        zorder=6,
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
            s=size * scale,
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
    for other in (*fig.axes[1:], *fig.legends):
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
    x, y, _ = np.moveaxis(ax.projection.transform_points(PLATE, lons, lats), -1, 0)
    for name, (levels, color, style, width) in lines.items():
        contours = ax.contour(
            x, y, fields[name], levels=levels, colors=color, linestyles=style, linewidths=width
        )
        contours.set_path_effects(HALO)
        if len(levels) > 1:
            for text in ax.clabel(contours, fmt="%d", fontsize=8):
                text.set_path_effects(HALO)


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
        points = ax.projection.transform_points(PLATE, *np.array(row.geometry.coords).T)[:, :2]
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
    ax.set_extent((west, east, south, north), crs=ax.projection)
    ax.text(0.99, 0.02, f"Fronts: WPC analysis, {label(when)}", transform=ax.transAxes,
            ha="right", fontsize=9, path_effects=HALO)  # fmt: skip


def _save_fronts(fig: Figure, base: Path, valid: datetime, data: Path) -> None:
    if wpc.available(valid, data):
        analysis, when = wpc.read(valid, data), wpc.analysis_time(valid)
        _save_overlay(fig, base, "fronts", lambda ax: _draw_fronts(ax, analysis, when))


def _draw_clouds(
    ax, region: Region, valid: datetime, data: Path, covered: Callable[..., np.ndarray]
) -> None:
    """Shade the ground and whiten the clouds, except where *covered* says there is colour."""
    west, east, south, north = ax.get_extent()
    box = ax.get_window_extent()
    columns, rows = round(box.width), round(box.height)
    x = west + (np.arange(columns) + 0.5) * (east - west) / columns
    y = north - (np.arange(rows) + 0.5) * (north - south) / rows
    places = PLATE.transform_points(ax.projection, *np.meshgrid(x, y))
    lons, lats = places[..., 0], places[..., 1]
    temperatures, when = satellite.read(valid, data, lats, lons)

    warm, cold = CLOUD_RANGE
    # A few steps are enough to see, and keep the image small.
    steps = np.round(np.clip((warm - temperatures) / (warm - cold), 0, 1) * CLOUD_STEPS)
    white = np.where(np.isfinite(temperatures), 0.25 + 0.75 * steps / CLOUD_STEPS, 0)
    image = GROUND_SHADE + white[..., None] * (1 - GROUND_SHADE)
    image[covered(lats, lons) | np.isnan(temperatures)] = 0
    ax.imshow(image, extent=(west, east, south, north), transform=ax.projection,
              interpolation="nearest", zorder=1)  # fmt: skip
    _draw_places(ax, region)
    ax.set_extent((west, east, south, north), crs=ax.projection)
    ax.text(0.01, 0.02, f"Clouds: {satellite.name(valid)} infrared, {label(when, minutes=True)}",
            transform=ax.transAxes, fontsize=9, path_effects=HALO, zorder=10)  # fmt: skip


def plot_ptype(
    model: str, valid: datetime, fxx: int, data: Path, output: Path, region: str = "us"
) -> Path:
    """Map a model's precipitation type.

    If ASOS reports were downloaded, they are drawn on top. The scores are for the whole
    country, so only its maps show them and save them as a CSV. Pressure, freezing lines and fronts are saved as
    separate see-through images, for the viewer to put on top.
    """
    lats, lons, flags = models.read_ptype(model, valid, fxx, data)
    area = REGIONS[region]
    fig, ax = _map(
        f"Precipitation type at {label(valid)}\n{_forecast(model, valid, fxx)}", area
    )
    map_lats, map_lons, types = _crop(area, lats, lons, dominant(flags))
    ax.pcolormesh(
        map_lons,
        map_lats,
        np.ma.masked_equal(types, 0),
        cmap=ListedColormap([PTYPE_STYLE[category][0] for category in CATEGORIES]),
        norm=BoundaryNorm(np.arange(0.5, len(CATEGORIES) + 1), len(CATEGORIES)),
        shading="nearest",
        transform=PLATE,
        zorder=2,
    )
    labels = {category: category for category in CATEGORIES}
    title = "Model"
    scores = None
    if asos.available(valid, data):
        title = "Model (filled) and ASOS (markers)"
        stations = asos.read(valid, data)
        _draw_stations(ax, stations, area.marker_scale)
        if region == "us":
            scores = verify_grid(flags, GridMatcher(lats, lons, MODELS[model].match_km), stations)
    if scores is not None:
        for row in scores.itertuples():
            pod, far = (f"{v:.2f}" if np.isfinite(v) else "N/A" for v in (row.pod, row.far))
            labels[row.category] += f": POD {pod}, FAR {far}, n={row.tp + row.fn}"
    # Colorado fills its map, so its legend goes underneath.
    place = {"loc": "lower left"} if region == "us" else {"loc": "outside lower center", "ncol": 4}
    (ax if region == "us" else fig).legend(
        handles=[Patch(color=PTYPE_STYLE[c][0], label=text) for c, text in labels.items()],
        **place,
        fontsize=9,
        title=title,
    ).set_zorder(10)
    path = _save(fig, output, "ptype", model, valid, fxx, region)
    if scores is not None:
        scores.to_csv(path.with_suffix(".csv"), index=False)
    if models.has_weather(model, valid, fxx, data):
        lats, lons, fields = models.read_weather(model, valid, fxx, data)
        lats, lons, *values = _crop(area, lats, lons, *fields.values())
        fields = dict(zip(fields, values))
        levels = np.arange(900, 1100, area.pressure_step)
        pressure = {"pressure": (levels, "#555555", "solid", 0.8)}
        for name, lines in (("pressure", pressure), ("freezing", FREEZING_LINES)):
            _save_overlay(
                fig, path, name, lambda ax, lines=lines: _draw_lines(ax, lats, lons, fields, lines)
            )
    _save_fronts(fig, path, valid, data)
    return path


def plot_accum(
    source: str, valid: datetime, fxx: int, data: Path, output: Path, region: str = "us"
) -> Path:
    """Map precipitation over the *fxx* hours before *valid*, from a model or MRMS.

    If a satellite scan was downloaded, its clouds are saved with MRMS maps as a separate
    see-through image that leaves the precipitation clear.
    """
    if source == "mrms":
        lats, lons, precip = mrms.read_accum(valid, fxx, data)
        subtitle = "MRMS analysis"
    else:
        lats, lons, precip = models.read_accum(source, valid, fxx, data)
        subtitle = _forecast(source, valid, fxx)
    area = REGIONS[region]
    fig, ax = _map(f"{fxx}-hour precipitation to {label(valid)}\n{subtitle}", area)
    if lats.ndim == 1:
        lons, lats = np.meshgrid(lons, lats)
    lats, lons, precip = _crop(area, lats, lons, precip)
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
    path = _save(fig, output, "accum", source, valid, fxx, region)
    if source == "mrms" and satellite.available(valid, data):
        # The analysis is on a regular grid, so its cells can be looked up.
        north, west = lats[0, 0], lons[0, 0]
        dy, dx = lats[1, 0] - north, lons[0, 1] - west

        def covered(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
            rows, columns = np.rint((lats - north) / dy), np.rint((lons - west) / dx)
            ny, nx = precip.shape
            inside = (rows >= 0) & (rows < ny) & (columns >= 0) & (columns < nx)
            at = np.where(inside, rows, 0).astype(int), np.where(inside, columns, 0).astype(int)
            return inside & (precip[at] >= ACCUM_LEVELS[0])

        _save_overlay(
            fig, path, "clouds", lambda ax: _draw_clouds(ax, area, valid, data, covered)
        )
    _save_fronts(fig, path, valid, data)
    return path
