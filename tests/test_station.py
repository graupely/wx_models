import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from wx_models import models, station

NOW = datetime(2026, 12, 23, 13, tzinfo=timezone.utc)


def report(minute, raw, **values):
    when = NOW.replace(hour=12, minute=minute)
    return {"obsTime": int(when.timestamp()), "rawOb": raw, **values}


def test_observations(requests_mock):
    requests_mock.get(
        station.METAR_URL,
        json=[
            report(55, "KLMO 231255Z RMK AO2 P0002 T1", temp=-5, wdir=190, wspd=10, wgst=20),
            report(35, "KLMO 231235Z RMK AO2 P0001 T1", temp=0, wdir=0, wspd=0),
        ],
    )
    first, last = station.observations("KLMO")
    assert first["temp"] == 32
    assert first["dir"] is None  # calm
    assert first["precip"] is None  # the hour is not over
    assert (last["temp"], last["wind"], last["gust"], last["dir"]) == (23, 11.5, 23, 190)
    assert last["precip"] == 0.02


def test_no_precipitation_group_means_a_dry_hour(requests_mock):
    requests_mock.get(station.METAR_URL, json=[report(55, "KLMO 231255Z RMK AO2 T1", temp=1)])
    (row,) = station.observations("KLMO")
    assert row["precip"] == 0
    assert row["wind"] is None


def test_forecast_reads_the_nearest_point(tmp_path, write_grib):
    run = NOW - timedelta(hours=1)
    lats, lons = np.arange(41.0, 38, -1), np.arange(253.0, 257)
    for fxx, total in ((1, 2.54), (2, 7.62)):
        shape = (3, 4)
        fields = {
            "2t": np.full(shape, 280.0),
            "10u": np.full(shape, 0.0),
            "10v": np.full(shape, 10.0),  # from the south
            "gust": np.full(shape, 15.0),
            "tp": np.full(shape, 99.0),
        }
        fields["2t"][1, 2] = 273.15
        fields["tp"][1, 2] = total
        write_grib(tmp_path / f"gfs_point_20261223_12z_f00{fxx}.grib2", fields, lats, lons)
    rows = station.forecast("gfs", run, 2, 40.1, -104.9, tmp_path)
    assert [row["temp"] for row in rows] == [32, 32]
    assert [row["precip"] for row in rows] == [pytest.approx(0.1), pytest.approx(0.2)]
    assert (rows[0]["wind"], rows[0]["gust"], rows[0]["dir"]) == (22.4, 33.6, 180)


def test_series_covers_two_days_ahead(tmp_path, requests_mock, monkeypatch):
    requests_mock.get(station.INFO_URL, json=[{"lat": 40.2, "lon": -105.2, "site": "Longmont"}])
    requests_mock.get(station.METAR_URL, status_code=204)
    asked = []
    monkeypatch.setattr(station, "forecast", lambda model, run, hours, *_: asked.append(hours))
    runs = {"hrrr": NOW - timedelta(hours=1), "gfs": NOW - timedelta(hours=7)}
    path = station.save_series("KLMO", runs, NOW, tmp_path, tmp_path)
    assert asked == [49, 55]
    assert json.loads(path.read_text())["series"]["observed"] == []


def test_unknown_station(tmp_path, requests_mock):
    requests_mock.get(station.INFO_URL, status_code=204)
    with pytest.raises(ValueError, match="does not know the station KXXX"):
        station.save_series("KXXX", {}, NOW, tmp_path, tmp_path)


def test_latest_run_waits_for_every_file(requests_mock):
    gfs, now = models.MODELS["gfs"], datetime(2026, 12, 23, 20, tzinfo=timezone.utc)
    for hour, ready in ((18, 404), (12, 200)):
        run = now.replace(hour=hour)
        requests_mock.head(gfs.url.format(run=run, fxx=120) + ".idx", status_code=200)
        requests_mock.head(gfs.rate_url.format(run=run, fxx=120) + ".idx", status_code=ready)
    assert models.latest_run("gfs", 120, now).hour == 12
