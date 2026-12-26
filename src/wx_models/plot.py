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
import pyproj
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.image import imsave
from matplotlib.patches import Patch
from scipy.spatial import cKDTree

from wx_models import asos, models, mrms, satellite, wpc
from wx_models.categories import CATEGORIES, DISPLAY_PRIORITY, dominant
from wx_models.clock import label
from wx_models.models import MODELS
from wx_models.scores import in_region
from wx_models.verify import GridMatcher, verify_grid

PLATE = ccrs.PlateCarree()
DPI = 130


@dataclass(frozen=True)
class Region:
    extent: tuple[float, float, float, float]  # west, east, south, north
    projection: ccrs.Projection
    size: tuple[float, float] = (9, 6)  # inches
    margin: float = 1  # degrees that the map's corners can reach outside of the extent
    scored: bool = False  # whether the scores at its stations are in the legend
    pressure_step: int = 4
    marker_scale: float = 0.5
    state_width: float = 0.4
    counties: bool = False
    cities: tuple[tuple[str, float, float], ...] = ()


REGIONS = {
    "us": Region((-123, -70, 24, 50), ccrs.LambertConformal(-96, 39), margin=20, scored=True),
    # The West Coast to the eastern border of Colorado.
    "west": Region(
        (-125, -102, 31.2, 49.2),
        ccrs.LambertConformal(-113.5, 40),
        size=(7.5, 8.1),
        margin=5,
        scored=True,
        marker_scale=0.7,
        state_width=0.8,
        cities=(
            ("Seattle", 47.606, -122.332),
            ("Portland", 45.515, -122.679),
            ("San Francisco", 37.775, -122.419),
            ("Los Angeles", 34.052, -118.244),
            ("Las Vegas", 36.172, -115.139),
            ("Phoenix", 33.448, -112.074),
            ("Boise", 43.615, -116.202),
            ("Salt Lake City", 40.761, -111.891),
            ("Billings", 45.783, -108.501),
            ("Albuquerque", 35.084, -106.650),
            ("Denver", 39.739, -104.990),
        ),
    ),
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

# Category -> (colour, marker, size). The colours also differ to people with colour blindness.
PTYPE_STYLE = {
    "Rain": ("#2ca25f", "o", 60),
    "Snow": ("#2563c9", "*", 110),
    "Freezing Rain": ("#b2182b", "D", 65),
    "Ice Pellets": ("#ffb347", "^", 65),
}
# Leave out what is closer than this, in points, to the same thing. Maps are 648 points wide.
STATION_GAP = 9
CENTER_GAP = 45
# NWS precipitation scale, inches. The last colour is for amounts above the last level.
ACCUM_LEVELS = [0.01, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 20]
ACCUM_COLORS = [
    "#c0e8ff", "#78c8ff", "#3090e0", "#1464b4", "#00c800", "#00a000", "#009600", "#006400",
    "#f0e800", "#e0c800", "#e09600", "#c06400", "#e00000", "#b40000", "#780000", "#e87dfc",
]  # fmt: skip
# Field -> (contour levels, colour, line style, width)
FREEZING_LINES = {"2 m": ([0], "#111111", "solid", 1.4), "850 mb": ([0], "#d0108c", "dashed", 1.4)}
# Clouds go from the ground's shade to grey between these temperatures in Celsius. The grey is
# darker than the lightest precipitation.
CLOUD_RANGE = (10, -50)
CLOUD_STEPS = 14
# An overcast sky in a model is large and even, so it is darker than the coldest satellite clouds.
OVERCAST = 0.6
GROUND_SHADE = np.array([0.16, 0.19, 0.24, 0.70])  # red, green, blue, opacity
CLOUD_SHADE = np.array([0.80, 0.81, 0.83, 1])
HALO = [effects.withStroke(linewidth=2.5, foreground="white")]


def _map(title: str, region: Region):
    fig = Figure(figsize=region.size, dpi=DPI, layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(projection=region.projection)
    ax.set_extent(region.extent, crs=PLATE)
    # Neutral land and sea, so light blue snow and light amounts stand out.
    ax.add_feature(cfeature.LAND, facecolor="#f7f5f0", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#e4e4e4", zorder=0)
    _draw_places(ax, region)
    ax.set_title(title, fontsize=13, fontweight="bold")
    return fig, ax


def _draw_places(ax, region: Region, states: str = "#777777", counties: str = "#999999") -> None:
    ax.add_feature(cfeature.STATES, linewidth=region.state_width, edgecolor=states, zorder=5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.6, edgecolor="#333333", zorder=5)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6, zorder=5)
    if region.counties:
        lines = cfeature.NaturalEarthFeature("cultural", "admin_2_counties", "10m")
        ax.add_feature(lines, linewidth=0.4, edgecolor=counties, facecolor="none", zorder=4)
    for name, lat, lon in region.cities:
        ax.plot(lon, lat, "s", color="black", markersize=3, transform=PLATE, zorder=9)
        ax.annotate(name, region.projection.transform_point(lon, lat, PLATE), (4, 3),
                    textcoords="offset points", fontsize=8, path_effects=HALO, zorder=9)  # fmt: skip


def _crop(region: Region, lats: np.ndarray, lons: np.ndarray, *fields: np.ndarray) -> list:
    """Cut 2-D arrays to the part of the grid that a map shows, and a little more."""
    west, east, south, north = region.extent
    margin = region.margin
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


def _spread_out(ax, lons, lats, gap: float) -> np.ndarray:
    """Return which places to draw, so that none is within *gap* points of an earlier one."""
    points = ax.projection.transform_points(PLATE, np.asarray(lons), np.asarray(lats))[:, :2]
    west, east, _, _ = ax.get_extent()
    width = ax.get_window_extent().width * 72 / ax.figure.dpi
    near = cKDTree(points).query_ball_point(points, gap * (east - west) / width)
    keep = np.ones(len(points), dtype=bool)
    for place, neighbours in enumerate(near):
        keep[place] = not any(keep[other] for other in neighbours if other < place)
    return keep


def _draw_stations(ax, stations: pd.DataFrame, scale: float) -> None:
    """Mark the reported types, with fewer markers where stations with the same type crowd."""
    for category in reversed(DISPLAY_PRIORITY):
        color, marker, size = PTYPE_STYLE[category]
        reported = np.array([category in types for types in stations["types"]], dtype=bool)
        subset = stations[reported]
        subset = subset[_spread_out(ax, subset["lon"], subset["lat"], STATION_GAP)]
        ax.scatter(
            subset["lon"],
            subset["lat"],
            c=color,
            marker=marker,
            s=size * scale,
            edgecolors="white",
            linewidths=0.8,
            path_effects=[effects.withStroke(linewidth=2, foreground="#222222"), effects.Normal()],
            transform=PLATE,
            zorder=8,
        )


def _draw_dry_stations(ax, stations: pd.DataFrame, scale: float) -> None:
    dry = stations[np.array([not types for types in stations["types"]], dtype=bool)]
    dry = dry[_spread_out(ax, dry["lon"], dry["lat"], STATION_GAP)]
    extent = ax.get_extent()
    ax.scatter(dry["lon"], dry["lat"], c="#555555", s=12 * scale, alpha=0.6, transform=PLATE)
    ax.set_extent(extent, crs=ax.projection)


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
        "COLD": {"color": "#0000ff", "path_effects": [ColdFront(size=3.5, spacing=2)]},
        "WARM": {"color": "#e00000", "path_effects": [WarmFront(size=3.5, spacing=2)]},
        "OCFNT": {"color": "#8000c0", "path_effects": [OccludedFront(size=3.5, spacing=2)]},
        "STNRY": {"path_effects": [StationaryFront(size=3.5, spacing=2)]},
        "TROF": {"color": "#a05000", "linestyle": "dashed", "linewidth": 1},
    }
    # Of the highs or lows in a cluster, only the strongest is labelled.
    centers = []
    for feature, weakest_last in (("HIGH", False), ("LOW", True)):
        found = analysis[analysis["feature"] == feature]
        found = found.sort_values("strength", ascending=weakest_last, kind="stable")
        if len(found):
            lons, lats = np.array([point.coords[0] for point in found["geometry"]]).T
            centers.append(found[_spread_out(ax, lons, lats, CENTER_GAP)])
    fronts = analysis[analysis["feature"].isin(styles)]
    for row in pd.concat([fronts, *centers]).itertuples():
        points = ax.projection.transform_points(PLATE, *np.array(row.geometry.coords).T)[:, :2]
        if row.feature in styles:
            ax.plot(*points.T, color="white", linewidth=2.5, alpha=0.8)
            ax.plot(*points.T, **{"linewidth": 1.2, **styles[row.feature]})
        else:
            x, y = points[0]
            if not (west < x < east and south < y < north):
                continue
            color = "#0000ff" if row.feature == "HIGH" else "#e00000"
            text = {"color": color, "ha": "center", "fontweight": "bold", "path_effects": HALO}
            ax.text(x, y, row.feature[0], fontsize=12, va="center", clip_on=True, **text)
            ax.annotate(f"{row.strength:.0f}", (x, y), (0, -6), textcoords="offset points",
                        fontsize=7, va="top", annotation_clip=True, **text)  # fmt: skip
    ax.set_extent((west, east, south, north), crs=ax.projection)
    ax.text(0.99, 0.02, f"Fronts: WPC analysis, {label(when)}", transform=ax.transAxes,
            ha="right", fontsize=9, path_effects=HALO)  # fmt: skip


def _save_fronts(fig: Figure, base: Path, valid: datetime, data: Path) -> None:
    if wpc.available(valid, data):
        analysis, when = wpc.read(valid, data), wpc.analysis_time(valid)
        _save_overlay(fig, base, "fronts", lambda ax: _draw_fronts(ax, analysis, when))


def _nearest(lats: np.ndarray, lons: np.ndarray, grid: str = "+proj=latlong") -> Callable:
    """Return a function that looks up a field of this grid at any places.

    *grid* is the projection in which the grid's rows and columns are straight. Places
    outside of the grid get the *missing* value.
    """
    project = pyproj.Proj(grid)
    lines = project(lons[0], lats[0])[0], project(lons[:, 0], lats[:, 0])[1]

    def look_up(field: np.ndarray, lats: np.ndarray, lons: np.ndarray, missing) -> np.ndarray:
        found, inside = [], np.ones(lats.shape, dtype=bool)
        for line, places in zip(lines, project(lons, lats)):
            order = np.argsort(line)
            line = line[order]
            index = np.searchsorted((line[1:] + line[:-1]) / 2, places)
            half = (line[1] - line[0]) / 2
            inside &= (places >= line[0] - half) & (places <= line[-1] + half)
            found.append(order[index])
        columns, rows = found
        return np.where(inside, field[rows, columns], missing)

    return look_up


def _draw_clouds(ax, region: Region, clouds: Callable, covered: Callable) -> None:
    """Shade the ground and the clouds, except where *covered* says there is colour.

    *clouds* returns how bright to draw them at some places, from 0 to 1 and NaN where that
    is not known, and the label for the map.
    """
    west, east, south, north = ax.get_extent()
    box = ax.get_window_extent()
    columns, rows = round(box.width), round(box.height)
    x = west + (np.arange(columns) + 0.5) * (east - west) / columns
    y = north - (np.arange(rows) + 0.5) * (north - south) / rows
    places = PLATE.transform_points(ax.projection, *np.meshgrid(x, y))
    lons, lats = places[..., 0], places[..., 1]
    amounts, text = clouds(lats, lons)
    # A few steps are enough to see, and keep the image small.
    amounts = np.round(amounts * CLOUD_STEPS) / CLOUD_STEPS
    image = GROUND_SHADE + np.nan_to_num(amounts)[..., None] * (CLOUD_SHADE - GROUND_SHADE)
    image[covered(lats, lons) | np.isnan(amounts)] = 0
    ax.imshow(image, extent=(west, east, south, north), transform=ax.projection,
              interpolation="nearest", zorder=1)  # fmt: skip
    _draw_places(ax, region, states="#222222", counties="#444444")  # darker than the clouds
    ax.set_extent((west, east, south, north), crs=ax.projection)
    ax.text(0.01, 0.02, f"Clouds: {text}", transform=ax.transAxes, fontsize=9,
            path_effects=HALO, zorder=10)  # fmt: skip


def _satellite_clouds(valid: datetime, data: Path) -> Callable:
    """Make the clouds as bright as their tops are cold."""
    warm, cold = CLOUD_RANGE

    def clouds(lats: np.ndarray, lons: np.ndarray) -> tuple[np.ndarray, str]:
        temperatures, when = satellite.read(valid, data, lats, lons)
        shade = 0.35 + 0.65 * np.clip((warm - temperatures) / (warm - cold), 0, 1)
        text = f"{satellite.name(valid)} infrared, {label(when, minutes=True)}"
        return np.where(np.isposinf(temperatures), 0, shade), text

    return clouds


def _model_clouds(
    model: str, valid: datetime, fxx: int, data: Path, region: Region
) -> Callable:
    """Make the clouds as bright as the share of the sky that they cover."""
    lats, lons, cover = _crop(region, *models.read_clouds(model, valid, fxx, data))
    look_up = _nearest(lats, lons, MODELS[model].grid)
    text = f"{MODELS[model].name} cloud cover, {label(valid)}"
    return lambda lats, lons: (OVERCAST * look_up(cover, lats, lons, np.nan), text)


def _add_legend(fig: Figure, ax, region: str, labels: dict[str, str], title: str) -> None:
    # The other regions fill their maps, so their legends go underneath.
    columns = 2 if REGIONS[region].scored else 4  # scores make the labels long
    outside = {"loc": "outside lower center", "ncol": columns}
    place = {"loc": "lower left"} if region == "us" else outside
    (ax if region == "us" else fig).legend(
        handles=[Patch(color=PTYPE_STYLE[c][0], label=text) for c, text in labels.items()],
        **place,
        fontsize=9,
        title=title,
    ).set_zorder(10)


def places_on_map(region: str, lats, lons) -> list[list[float] | None]:
    """Return where places are in the image of a type map, or None if they are not on it.

    Positions are shares of the image's width and height, from its top left.
    """
    fig, ax = _map("Precipitation type\nand its forecast", REGIONS[region])
    _add_legend(fig, ax, region, {category: category for category in CATEGORIES}, "Model")
    fig.draw_without_rendering()
    points = ax.projection.transform_points(PLATE, np.asarray(lons), np.asarray(lats))[:, :2]
    pixels = ax.transData.transform(points)
    inside = ax.get_window_extent()
    width, height = fig.canvas.get_width_height()
    return [
        [round(x / width, 4), round(1 - y / height, 4)] if inside.contains(x, y) else None
        for x, y in pixels.tolist()
    ]


def plot_ptype(
    model: str, valid: datetime, fxx: int, data: Path, output: Path, region: str = "us"
) -> Path:
    """Map a model's precipitation type.

    If ASOS reports were downloaded, the types they report are drawn on top. Maps of the
    country and of the West show scores for all of their stations, and save them as a CSV. Stations
    without precipitation, pressure, freezing lines and fronts are saved as separate see-through
    images, for the viewer to put on top.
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
    scores = stations = None
    if asos.available(valid, data):
        title = "Model (filled) and ASOS (markers)"
        stations = asos.read(valid, data)
        _draw_stations(ax, stations, area.marker_scale)
        if area.scored:
            matcher = GridMatcher(lats, lons, MODELS[model].match_km)
            scores = verify_grid(flags, matcher, stations[in_region(region, stations)])
    if scores is not None:
        for row in scores.itertuples():
            pod, far = (f"{v:.2f}" if np.isfinite(v) else "N/A" for v in (row.pod, row.far))
            labels[row.category] += f": POD {pod}, FAR {far}, n={row.tp + row.fn}"
    _add_legend(fig, ax, region, labels, title)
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
    if stations is not None:
        scale = area.marker_scale
        _save_overlay(fig, path, "dry", lambda ax: _draw_dry_stations(ax, stations, scale))
    _save_fronts(fig, path, valid, data)
    return path


def plot_accum(
    source: str, valid: datetime, fxx: int, data: Path, output: Path, region: str = "us"
) -> Path:
    """Map precipitation over the *fxx* hours before *valid*, from a model or MRMS.

    If clouds were downloaded, from a satellite for MRMS and from the model itself for a
    model, they are saved as a separate see-through image that leaves the precipitation clear.
    """
    if source == "mrms":
        lats, lons, precip = mrms.read_accum(valid, fxx, data)
        subtitle = "MRMS analysis"
    else:
        lats, lons, precip = models.read_accum(source, valid, fxx, data)
        length = models.lead(source, valid, fxx)
        subtitle = _forecast(source, valid, length)
        if length > fxx:
            subtitle = f"Last {'hour' if fxx == 1 else f'{fxx} hours'} of the {subtitle}"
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
    clouds = None
    if source == "mrms":
        if satellite.available(valid, data):
            clouds = _satellite_clouds(valid, data)
    elif models.has_clouds(source, valid, length, data):
        clouds = _model_clouds(source, valid, length, data, area)
    if clouds:
        look_up = _nearest(lats, lons, MODELS[source].grid if source in MODELS else "+proj=latlong")
        colored = precip >= ACCUM_LEVELS[0]

        def covered(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
            return look_up(colored, lats, lons, False)

        _save_overlay(fig, path, "clouds", lambda ax: _draw_clouds(ax, area, clouds, covered))
    _save_fronts(fig, path, valid, data)
    return path
