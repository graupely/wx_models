from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from wx_models import models
from wx_models.models import MODELS, byte_range, download_accum, download_ptype, rate_blocks

RUN = datetime(2026, 2, 28, 18, tzinfo=timezone.utc)
INDEX = """1:0:d=2026022818:UGRD:10 m above ground:6 hour fcst:
1.1:0:d=2026022818:VGRD:10 m above ground:6 hour fcst:
2:4:d=2026022818:APCP:surface:0-6 hour acc fcst:
3:8:d=2026022818:APCP:surface:0-6 hour acc fcst:
4:12:d=2026022818:CSNOW:surface:6 hour fcst:
5:16:d=2026022818:CICEP:surface:6 hour fcst:
6:20:d=2026022818:CFRZR:surface:6 hour fcst:
7:24:d=2026022818:CRAIN:surface:6 hour fcst:
8:28:d=2026022818:CRAIN:surface:0-6 hour ave fcst:
9:32:d=2026022818:APCP:surface:0-1 day acc fcst:
"""


def serve(requests_mock, model, fxx, status_code=206):
    url = MODELS[model].url.format(run=RUN, fxx=fxx)
    requests_mock.get(url + ".idx", text=INDEX)
    requests_mock.get(url, content=b"GRIB", status_code=status_code)


def test_byte_range():
    assert byte_range(INDEX, "UGRD:10 m above ground:6 hour fcst") == "bytes=0-3"
    assert byte_range(INDEX, "APCP:surface:0-6 hour acc fcst") == "bytes=4-7"
    assert byte_range(INDEX, "APCP:surface:0-1 day acc fcst") == "bytes=32-"
    with pytest.raises(ValueError, match="not in the GRIB index"):
        byte_range(INDEX, "CRAIN:surface:16 hour fcst")


@pytest.mark.parametrize("model", MODELS)
def test_download_ptype_uses_instantaneous_flags_once(model, tmp_path, requests_mock):
    serve(requests_mock, model, 6)
    url = MODELS[model].url.format(run=RUN, fxx=6)
    requests_mock.get(
        url, status_code=206, content=lambda request, _: f"{request.headers['Range']} ".encode()
    )
    for _ in range(2):
        path = download_ptype(model, RUN + timedelta(hours=6), 6, tmp_path)
    # The parts are fetched at the same time, but saved in order.
    assert path.read_bytes() == b"bytes=24-27 bytes=12-15 bytes=20-23 bytes=16-19 "
    assert len(requests_mock.request_history) == 5  # the index, then each part once


def test_download_accum_for_whole_days(tmp_path, requests_mock):
    serve(requests_mock, "hrrr", 24)
    download_accum("hrrr", RUN + timedelta(hours=24), 24, tmp_path)
    assert requests_mock.last_request.headers["Range"] == "bytes=32-"


@pytest.mark.parametrize(
    ("fxx", "expected"),
    [(1, [(0, 1)]), (6, [(0, 6)]), (9, [(0, 6), (6, 9)]), (18, [(0, 6), (6, 12), (12, 18)])],
)
def test_rate_blocks(fxx, expected):
    assert rate_blocks(fxx) == expected


def test_gfs_accum_downloads_and_adds_each_block(tmp_path, requests_mock, monkeypatch):
    for start, end in ((0, 6), (6, 9)):
        url = MODELS["gfs"].rate_url.format(run=RUN, fxx=end)
        requests_mock.get(url + ".idx", text=f"1:0:d=x:PRATE:surface:{start}-{end} hour ave fcst:")
        requests_mock.get(url, content=b"GRIB", status_code=206)
    valid = RUN + timedelta(hours=9)
    paths = download_accum("gfs", valid, 9, tmp_path)
    assert len(paths) == 2

    # 2 mm per hour for 6 hours, then 1 mm per hour for 3 hours.
    rates = dict(zip(paths, (2 / 3600, 1 / 3600), strict=True))
    monkeypatch.setattr(models, "_read", lambda path: (None, None, {"prate": rates[path]}))
    _, _, precip = models.read_accum("gfs", valid, 9, tmp_path)
    assert precip == pytest.approx(15 / 25.4)


def test_download_rejects_whole_file(tmp_path, requests_mock):
    serve(requests_mock, "hrrr", 6, status_code=200)
    with pytest.raises(RuntimeError, match="byte range"):
        download_accum("hrrr", RUN + timedelta(hours=6), 6, tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("model", "hour", "fxx", "expected"),
    [
        ("hrrr", 19, 18, True),
        ("hrrr", 19, 24, False),
        ("hrrr", 18, 48, True),
        ("hrrr", 18, 54, False),
        ("gfs", 18, 48, True),
        ("gfs", 19, 6, False),
        ("gfs", 19, 7, True),
        ("gfs", 18, 240, True),
        ("gfs", 19, 121, False),
    ],
)
def test_which_forecasts_exist(model, hour, fxx, expected):
    assert MODELS[model].has(RUN.replace(hour=hour), fxx) is expected


def test_read_cuts_global_grids_and_converts_units(tmp_path, write_grib):
    lats, lons = np.arange(90.0, -91, -10), np.arange(0.0, 360, 10)
    rate = np.zeros((len(lats), len(lons)))
    rate[lats == 40, lons == 260] = 25.4 / 3600 / 6
    write_grib(tmp_path / "gfs_rate_20260228_18z_f006.grib2", {"prate": rate}, lats, lons)

    lats, lons, precip = models.read_accum("gfs", RUN + timedelta(hours=6), 6, tmp_path)
    assert (lats.min(), lats.max(), lons.min(), lons.max()) == (20, 50, -130, -60)
    row, column = np.unravel_index(precip.argmax(), precip.shape)
    assert (lats[row, column], lons[row, column]) == (40, -100)
    assert precip.max() == pytest.approx(1, rel=1e-3)
    assert (precip > 0.01).sum() == 1


def test_read_ptype_keeps_each_flag_apart(tmp_path, write_grib):
    lats, lons = np.array([40.0, 30.0]), np.array([250.0, 260.0])
    flags = {
        "crain": [[1, 1], [0, 0]],
        "csnow": [[0, 1], [0, 0]],
        "cfrzr": [[0, 0], [1, 0]],
        "cicep": [[0, 0], [0, 0]],
    }
    write_grib(tmp_path / "gfs_ptype_20260228_18z_f006.grib2", flags, lats, lons)
    _, _, result = models.read_ptype("gfs", RUN + timedelta(hours=6), 6, tmp_path)
    assert result["Rain"].tolist() == [[True, True], [False, False]]
    assert result["Snow"].tolist() == [[False, True], [False, False]]
    assert result["Freezing Rain"].tolist() == [[False, False], [True, False]]
    assert not result["Ice Pellets"].any()


def test_intensity_is_at_the_valid_time_and_in_mm_per_hour(tmp_path, requests_mock, write_grib):
    url = MODELS["gfs"].url.format(run=RUN, fxx=6)
    average, now = (f"PRATE:surface:{when} fcst:" for when in ("0-6 hour ave", "6 hour"))
    requests_mock.get(url + ".idx", text=f"1:0:d=x:{average}\n2:4:d=x:{now}\n3:9:d=x:TMP:")
    requests_mock.get(url, status_code=206, content=b"rate")
    path = models.download_intensity("gfs", RUN + timedelta(hours=6), 6, tmp_path)
    assert requests_mock.last_request.headers["Range"] == "bytes=4-8"
    write_grib(path, {"prate": [[0.001, 0], [0, 0]]}, np.array([40.0, 30.0]), np.array([250.0, 260.0]))
    rate = models.read_intensity("gfs", RUN + timedelta(hours=6), 6, tmp_path)
    assert rate == pytest.approx(np.array([[3.6, 0], [0, 0]]), abs=1e-3)


@pytest.mark.parametrize(("model", "pressure"), [("hrrr", "MSLMA"), ("gfs", "PRMSL")])
def test_download_weather(model, pressure, tmp_path, requests_mock):
    names = (f"{pressure}:mean sea level", "TMP:2 m above ground", "TMP:850 mb", "PRES:surface")
    lines = [f"{i}:{i * 4}:d=x:{name}:6 hour fcst:" for i, name in enumerate(names)]
    url = MODELS[model].url.format(run=RUN, fxx=6)
    requests_mock.get(url + ".idx", text="\n".join(lines))
    requests_mock.get(url, content=b"GRIB", status_code=206)
    path = models.download_weather(model, RUN + timedelta(hours=6), 6, tmp_path)
    assert path.read_bytes() == b"GRIB" * 4
    assert models.has_weather(model, RUN + timedelta(hours=6), 6, tmp_path)


def test_clouds_are_for_the_valid_time(tmp_path, requests_mock, write_grib):
    valid = RUN + timedelta(hours=6)
    url = MODELS["gfs"].url.format(run=RUN, fxx=6)
    periods = ("0-6 hour ave", "6 hour", "7 hour")
    lines = [f"{i}:{i * 4}:d=x:TCDC:entire atmosphere:{p} fcst:" for i, p in enumerate(periods)]
    requests_mock.get(url + ".idx", text="\n".join(lines))
    requests_mock.get(url, content=b"GRIB", status_code=206)
    path = models.download_clouds("gfs", valid, 6, tmp_path)
    assert requests_mock.last_request.headers["Range"] == "bytes=4-7"
    assert models.has_clouds("gfs", valid, 6, tmp_path)

    lats, lons = [40.0, 39.0], [255.0, 256.0]
    write_grib(path, {"tcc": [[0, 25], [50, 100]]}, lats, lons)
    _, _, cover = models.read_clouds("gfs", valid, 6, tmp_path)
    assert np.allclose(cover, [[0, 0.25], [0.5, 1]])


def test_read_weather_hides_850_mb_underground(monkeypatch, tmp_path):
    ones = np.ones((40, 40))
    surface = 100000 * ones
    surface[:, :20] = 80000
    fields = {"prmsl": 101200 * ones, "t2m": 273.15 * ones, "t": 283.15 * ones, "sp": surface}
    monkeypatch.setattr(models, "_read", lambda path: (ones, ones, fields))
    _, _, weather = models.read_weather("gfs", RUN, 6, tmp_path)
    assert weather["pressure"] == pytest.approx(1012 * ones)
    assert weather["2 m"] == pytest.approx(0 * ones, abs=1e-6)
    assert np.isnan(weather["850 mb"][:, :15]).all()
    assert weather["850 mb"][:, 25:] == pytest.approx(10)


@pytest.mark.parametrize(
    ("model", "hour", "hours", "expected"),
    [("hrrr", 18, 1, 1), ("gfs", 18, 1, 6), ("gfs", 18, 3, 6), ("gfs", 21, 1, 3),
     ("gfs", 18, 12, 12), ("gfs", 21, 6, 9), ("gfs", 21, 240, 243), ("hrrr", 21, 18, 18),
     ("hrrr", 21, 24, 27), ("hrrr", 21, 48, None), ("hrrr", 18, 60, None)],
)  # fmt: skip
def test_lead(model, hour, hours, expected):
    assert models.lead(model, RUN.replace(hour=hour), hours) == expected


def test_short_gfs_total_is_the_end_of_a_longer_one(tmp_path, requests_mock, write_grib):
    valid = RUN + timedelta(hours=6)
    for end in (5, 6):
        url = MODELS["gfs"].rate_url.format(run=RUN, fxx=end)
        requests_mock.get(url + ".idx", text=f"1:0:d=x:PRATE:surface:0-{end} hour ave fcst:")
        requests_mock.get(url, content=b"GRIB", status_code=206)
    paths = download_accum("gfs", valid, 1, tmp_path)
    paths.sort()
    assert [path.name[-10:] for path in paths] == ["f005.grib2", "f006.grib2"]

    # 5 inches in 5 hours, then 2 more, or no more.
    lats, lons = [40.0, 39.0], [255.0, 256.0]
    for path, inches in zip(paths, ([[5, 5]] * 2, [[7, 5]] * 2)):
        seconds = int(path.name[-7]) * 3600
        write_grib(path, {"prate": np.array(inches) * 25.4 / seconds}, lats, lons)
    _, _, total = models.read_accum("gfs", valid, 1, tmp_path)
    assert np.allclose(total, [[2, 0], [2, 0]], atol=1e-3)
    assert (total >= 0).all()


def test_the_end_of_a_long_gfs_forecast_needs_one_file(tmp_path, requests_mock):
    url = MODELS["gfs"].rate_url.format(run=RUN, fxx=48)
    requests_mock.get(url + ".idx", text="1:0:d=x:PRATE:surface:42-48 hour ave fcst:")
    requests_mock.get(url, content=b"GRIB", status_code=206)
    (path,) = download_accum("gfs", RUN + timedelta(hours=48), 6, tmp_path, 48)
    assert path.name.endswith("f048.grib2")
