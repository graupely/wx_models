from datetime import datetime, timezone

import numpy as np
import pyproj
import pytest
from cartopy.mpl.geoaxes import GeoAxes
from matplotlib.image import imread

from wx_models import plot
from wx_models.plot import plot_accum, plot_ptype

VALID = datetime(2026, 2, 28, 18, tzinfo=timezone.utc)
LATS = np.arange(60.0, 9.0, -10)
LONS = np.arange(220.0, 311.0, 10)
HEADER = "station,valid,lat,lon,metar\n"


@pytest.fixture(autouse=True)
def no_coastlines(monkeypatch):
    """Coastlines are downloaded, which tests should not do."""
    monkeypatch.setattr(GeoAxes, "add_feature", lambda *args, **kwargs: None)


@pytest.fixture
def ptype_data(tmp_path, write_grib):
    shape = (len(LATS), len(LONS))
    flags = {name: np.zeros(shape) for name in ("crain", "csnow", "cfrzr", "cicep")}
    flags["csnow"][LATS == 40] = 1
    write_grib(tmp_path / "gfs_ptype_20260228_12z_f006.grib2", flags, LATS, LONS)
    return tmp_path


def test_plot_ptype_without_asos(ptype_data):
    path = plot_ptype("gfs", VALID, 6, ptype_data, ptype_data / "output")
    assert path.name == "ptype_gfs_20260228_18z_f006.png"
    assert path.stat().st_size > 0


def test_dry_stations_are_drawn_apart(ptype_data):
    (ptype_data / "asos_20260228_18z.csv").write_text(HEADER)
    args = ("gfs", VALID, 6, ptype_data, ptype_data / "output")
    without = imread(plot_ptype(*args))
    (ptype_data / "asos_20260228_18z.csv").write_text(
        HEADER + "KBBB,2026-02-28T17:55:00+00:00,30,-100,KBBB 281755Z CLR RMK AO2\n"
    )
    path = plot_ptype(*args)
    assert (imread(path) == without).all()
    dots = imread(path.with_name(f"{path.stem}_dry.png"))[..., 3]
    assert 20 < (dots > 0).sum() < 200


def test_mrms_types_fill_the_map_and_stations_are_on_top(tmp_path, write_grib):
    lats, lons = np.arange(50.0, 24, -0.25), np.arange(235.0, 292, 0.25)
    flag = np.full((len(lats), len(lons)), 3)
    write_grib(tmp_path / "mrms_ptype_20260228_18z.grib2", {"tp": flag}, lats, lons)
    (tmp_path / "asos_20260228_18z.csv").write_text(
        HEADER + "KAAA,2026-02-28T17:55:00+00:00,40,-100,KAAA 281755Z -FZRA RMK AO2\n"
    )
    path = plot_ptype("mrms", VALID, 0, tmp_path, tmp_path / "output")
    assert path.name == "ptype_mrms_20260228_18z_f000.png"
    pixels = imread(path)[:500, :, :3]  # without the legend
    blue, red = ([int(c[i : i + 2], 16) / 255 for i in (1, 3, 5)] for c in ("#2563c9", "#b2182b"))
    assert np.isclose(pixels, blue, atol=0.01).all(axis=-1).mean() > 0.3
    assert 5 < np.isclose(pixels, red, atol=0.01).all(axis=-1).sum() < 200


def test_crowded_places_are_thinned():
    _, ax = plot._map("", plot.REGIONS["us"])
    # The map is about 5000 km and 600 points wide, so half a degree is about 5 points.
    lats, lons = np.array([40, 40.5, 41, 30]), np.array([-96, -96, -96, -96])
    assert plot._spread_out(ax, lons, lats, 9).tolist() == [True, False, True, True]
    assert plot._spread_out(ax, lons[:0], lats[:0], 9).tolist() == []


def test_plot_accum(tmp_path, write_grib):
    rate = np.full((len(LATS), len(LONS)), 1 / 3600)
    write_grib(tmp_path / "gfs_rate_20260228_12z_f006.grib2", {"prate": rate}, LATS, LONS)
    path = plot_accum("gfs", VALID, 6, tmp_path, tmp_path / "output")
    assert path.name == "accum_gfs_20260228_18z_f006.png"
    assert path.stat().st_size > 0


def test_overlays_fit_the_map(ptype_data, write_grib):
    warm_south = np.repeat(303.15 - (LATS[:, None] - 10), len(LONS), axis=1)
    surface = np.full(warm_south.shape, 100000.0)
    fields = {"prmsl": surface + 50 * (LONS - 265), "2t": warm_south, "sp": surface}
    write_grib(ptype_data / "gfs_weather_20260228_12z_f006.grib2", fields, LATS, LONS)
    with open(ptype_data / "gfs_weather_20260228_12z_f006.grib2", "ab") as file:
        write_grib(ptype_data / "850.grib2", {"t": warm_south}, LATS, LONS)
        file.write((ptype_data / "850.grib2").read_bytes())
    path = plot_ptype("gfs", VALID, 6, ptype_data, ptype_data / "output")
    base = imread(path)
    for name in ("pressure", "freezing"):
        overlay = imread(path.with_name(f"{path.stem}_{name}.png"))
        assert overlay.shape == base.shape
        drawn = overlay[..., 3] > 0
        assert 0.001 < drawn.mean() < 0.2
        # Nothing over the title or the legend, in the lower left.
        assert not drawn[:60].any()
        assert not drawn[-100:-60, 20:200].any()


@pytest.mark.parametrize("region", ["us", "colorado"])
def test_data_fills_the_map(region, tmp_path, write_grib):
    lats, lons = np.arange(60.0, 14, -1), np.arange(215.0, 316)
    rate = np.full((len(lats), len(lons)), 1.2 * 25.4 / 6 / 3600)  # 1.2 inches in all
    write_grib(tmp_path / "gfs_rate_20260228_12z_f006.grib2", {"prate": rate}, lats, lons)
    pixels = imread(plot_accum("gfs", VALID, 6, tmp_path, tmp_path / "output", region))
    green = np.isclose(pixels[..., :3], [0, 160 / 255, 0], atol=0.01).all(axis=-1)
    rows, columns = np.flatnonzero(green[:640].any(axis=1)), np.flatnonzero(green[:640].any(axis=0))
    inside = green[rows[0] + 2 : rows[-1] - 2, columns[0] + 2 : columns[-1] - 2]
    corners = [inside[i, j] for i in (0, -1) for j in (0, -1)]
    assert all(corners)


def test_clouds_go_around_the_precipitation(tmp_path, write_grib, write_goes):
    lats, lons = 42 - np.arange(600) / 100, 249 + np.arange(1000) / 100
    rain = (lats[:, None] < 39.3) & (lons < 254.4)  # its corner is at 39.3 N, 105.6 W
    inches = np.where(rain, 25.4, 0)
    write_grib(tmp_path / "mrms_accum_20260228_18z_01h.grib2", {"tp": inches}, lats, lons)
    args = ("mrms", VALID, 1, tmp_path, tmp_path / "output", "colorado")
    path = plot_accum(*args)
    clouds = path.with_name(f"{path.stem}_clouds.png")
    assert not clouds.exists()

    write_goes(tmp_path, VALID, cloud=(39.3, -105.6), kelvin=213.15)
    base, pixels = imread(plot_accum(*args)), imread(clouds)
    assert pixels.shape == base.shape[:2] + (4,)
    green = np.isclose(base[:600, :, :3], [0, 160 / 255, 0], atol=0.01).all(axis=-1)
    cloudy = np.isclose(pixels[:600], plot.CLOUD_SHADE, atol=0.01).all(axis=-1)
    assert (pixels[:600][green][:, 3] == 0).mean() > 0.97  # city names and edges aside
    assert not cloudy[green].any()
    # The cloud reaches about 30 pixels from the rain's corner, on its three dry sides.
    x = np.flatnonzero(green.sum(axis=0) > 50).max()
    y = np.flatnonzero(green[:, x - 10]).min()
    assert cloudy[y - 15 : y + 15, x + 3 : x + 15].all()
    assert cloudy[y - 25 : y - 10, x - 15 : x + 10].all()
    assert not cloudy[[y - 60, y + 60], x + 3 : x + 15].any()


def test_model_clouds_are_shaded_by_their_cover(tmp_path, write_grib):
    lats, lons = np.arange(60.0, 14, -0.5), np.arange(215.0, 316, 0.5)
    shape = (len(lats), len(lons))
    rate = {"prate": np.zeros(shape)}
    write_grib(tmp_path / "gfs_rate_20260228_12z_f006.grib2", rate, lats, lons)
    cover = np.broadcast_to(np.where(lons < 254.4, 100, 0), shape)
    write_grib(tmp_path / "gfs_clouds_20260228_12z_f006.grib2", {"tcc": cover}, lats, lons)
    path = plot_accum("gfs", VALID, 6, tmp_path, tmp_path / "output", "colorado")
    pixels = imread(path.with_name(f"{path.stem}_clouds.png"))
    overcast = plot.GROUND_SHADE + plot.OVERCAST * (plot.CLOUD_SHADE - plot.GROUND_SHADE)
    sky = [
        np.isclose(pixels[..., 3], shade[3], atol=0.03) for shade in (overcast, plot.GROUND_SHADE)]
    columns = [np.nonzero(where)[1] for where in sky]
    assert abs(np.percentile(columns[0], 99) - np.percentile(columns[1], 1)) < 12
    assert len(columns[0]) > 50_000 and len(columns[1]) > 50_000


def test_places_are_looked_up_in_the_hrrr_grid():
    grid = plot.MODELS["hrrr"].grid
    x, y = np.meshgrid(np.arange(10) * 3000.0, np.arange(6) * 3000.0)
    lons, lats = pyproj.Proj(grid)(x, y, inverse=True)
    field = np.arange(60.0).reshape(6, 10)
    look_up = plot._nearest(lats, lons, grid)
    near = pyproj.Proj(grid)(x + 1400, y - 1400, inverse=True)
    assert (look_up(field, near[1], near[0], np.nan) == field).all()
    assert np.isnan(look_up(field, np.array([lats[0, 0] - 0.1]), lons[0, :1], np.nan)).all()
