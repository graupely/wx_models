from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from cartopy.mpl.geoaxes import GeoAxes
from matplotlib.image import imread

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
    assert not path.with_suffix(".csv").exists()


@pytest.mark.parametrize(
    ("reports", "hits"),
    [
        ("", 0),
        (
            ("KAAA,2026-02-28T17:55:00+00:00,40,-100,KAAA 281755Z -SN RMK AO2\n"
             "KBBB,2026-02-28T17:55:00+00:00,30,-100,KBBB 281755Z CLR RMK AO2\n"),
            1,
        ),
    ],
)
def test_plot_ptype_with_asos(ptype_data, reports, hits):
    (ptype_data / "asos_20260228_18z.csv").write_text(HEADER + reports)
    path = plot_ptype("gfs", VALID, 6, ptype_data, ptype_data / "output")
    scores = pd.read_csv(path.with_suffix(".csv")).set_index("category")
    assert scores.loc["Snow", ["tp", "fn", "fp"]].tolist() == [hits, 0, 0]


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
    (ptype_data / "wpc_20260228_18z.txt").write_text(
        "VALID 022818Z\nHIGHS 1030 4020855\nLOWS 993 3500995\nCOLD 3500995 3001010\n"
        "WARM 3500995 3500900\nSTNRY 4501000 4500900\nOCFNT 3500995 4001000\nTROF 4001100 3801080\n"
    )
    path = plot_ptype("gfs", VALID, 6, ptype_data, ptype_data / "output")
    base = imread(path)
    for name in ("pressure", "freezing", "fronts"):
        overlay = imread(path.with_name(f"{path.stem}_{name}.png"))
        assert overlay.shape == base.shape
        drawn = overlay[..., 3] > 0
        assert 0.001 < drawn.mean() < 0.2
        # Nothing over the title or the legend, in the lower left.
        assert not drawn[:60].any()
        assert not drawn[-100:-60, 20:200].any()


def test_colorado_map_has_no_national_scores(ptype_data):
    (ptype_data / "asos_20260228_18z.csv").write_text(HEADER)
    path = plot_ptype("gfs", VALID, 6, ptype_data, ptype_data / "output", "colorado")
    assert path.name == "ptype_gfs_20260228_18z_f006_colorado.png"
    assert imread(path).shape == (780, 1170, 4)
    assert not path.with_suffix(".csv").exists()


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
