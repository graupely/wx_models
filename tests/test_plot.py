from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from cartopy.mpl.geoaxes import GeoAxes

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
