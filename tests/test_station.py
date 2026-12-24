import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from requests_mock import ANY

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


def test_a_broken_gauge_is_not_a_dry_hour(requests_mock):
    raw = "KLMO 231255Z -SN RMK AO2 T1 PNO $"
    requests_mock.get(station.METAR_URL, json=[report(55, raw, temp=1)])
    (row,) = station.observations("KLMO")
    assert row["precip"] is None


LATS, LONS = np.arange(41.0, 38, -1), np.arange(253.0, 257)


def field(value, at_point):
    """Return a field with its own value at 40 N, 105 W."""
    values = np.full((3, 4), float(value))
    values[1, 2] = at_point
    return values


def test_forecast_reads_the_nearest_point(tmp_path, write_grib):
    run = NOW - timedelta(hours=1)
    write_grib(tmp_path / "hrrr_pointterrain_20261223_12z_f001.grib2", {"orog": field(0, 1500)},
               LATS, LONS)  # fmt: skip
    for fxx, total in ((1, 2.54), (2, 7.62)):
        fields = {"2t": field(280, 273.15), "10u": field(0, 0), "10v": field(10, 10),
                  "gust": field(15, 15), "tp": field(99, total)}  # fmt: skip
        write_grib(tmp_path / f"hrrr_point_20261223_12z_f00{fxx}.grib2", fields, LATS, LONS)
    rows = station.forecast("hrrr", run, 1, 2, 40.1, -97.5 - 7.4, 1535, tmp_path)
    assert [row["temp"] for row in rows] == [32, 32]
    assert [row["precip"] for row in rows] == [pytest.approx(0.1), pytest.approx(0.2)]
    # From the south on the HRRR grid, which is turned by about 5 degrees here.
    assert (rows[0]["wind"], rows[0]["gust"], rows[0]["dir"]) == (22.4, 33.6, 175)
    # Starting later still gives the precipitation of one hour, not of the run so far.
    assert station.forecast("hrrr", run, 2, 2, 40.1, -104.9, 1535, tmp_path) == rows[1:]


def test_gfs_adds_up_rates_and_takes_gusts_from_its_other_file(tmp_path, write_grib):
    run = NOW - timedelta(hours=1)
    fine = LONS[1:]
    write_grib(tmp_path / "gfs_surfaceterrain_20261223_12z_f001.grib2",
               {"orog": field(0, 1500)[:, 1:]}, LATS, fine)  # fmt: skip
    write_grib(tmp_path / "gfs_gustterrain_20261223_12z_f001.grib2", {"orog": field(0, 1500)},
               LATS, LONS)  # fmt: skip
    # Rates are averages since the last multiple of 6 hours. It rains 1 mm in the sixth hour,
    # 2 mm in the seventh and none in the eighth.
    rates = dict.fromkeys(range(1, 6), 0) | {6: 1 / 6, 7: 2, 8: 1}
    for fxx, rate in rates.items():
        fields = {"2t": field(280, 273.15), "10u": field(0, 0), "10v": field(10, 10),
                  "prate": field(9, rate / 3600)}  # fmt: skip
        fields = {name: values[:, 1:] for name, values in fields.items()}
        write_grib(tmp_path / f"gfs_surface_20261223_12z_f00{fxx}.grib2", fields, LATS, fine)
        write_grib(tmp_path / f"gfs_gust_20261223_12z_f00{fxx}.grib2", {"gust": field(1, 15)},
                   LATS, LONS)  # fmt: skip
    rows = station.forecast("gfs", run, 1, 8, 40.1, -104.9, 1535, tmp_path)
    inches = [0] * 5 + [1 / 25.4, 2 / 25.4, 0]
    assert [row["precip"] for row in rows] == pytest.approx(inches, abs=0.001)
    assert (rows[0]["temp"], rows[0]["gust"], rows[0]["dir"]) == (32, 33.6, 180)
    assert station.forecast("gfs", run, 7, 8, 40.1, -104.9, 1535, tmp_path) == rows[6:]


def test_a_gust_is_never_below_the_wind(tmp_path, write_grib):
    write_grib(tmp_path / "hrrr_pointterrain_20261223_12z_f001.grib2", {"orog": field(0, 0)},
               LATS, LONS)  # fmt: skip
    fields = {"2t": field(280, 280), "10u": field(0, 0), "10v": field(10, 10),
              "gust": field(8, 8), "tp": field(0, 0)}  # fmt: skip
    write_grib(tmp_path / "hrrr_point_20261223_12z_f001.grib2", fields, LATS, LONS)
    (row,) = station.forecast("hrrr", NOW - timedelta(hours=1), 1, 1, 40, -105, None, tmp_path)
    assert row["gust"] == row["wind"] == 22.4


def test_a_point_far_off_in_height_is_not_used(tmp_path, write_grib):
    path = tmp_path / "terrain.grib2"
    heights = field(2500, 1825)
    heights[1, 3] = 1507
    write_grib(path, {"orog": heights}, LATS, LONS)

    def point(height):
        return divmod(station.grid_point(path, 40.1, -104.9, height)[1], len(LONS))

    assert point(1535) == (1, 3)
    assert point(1800) == (1, 2)
    assert point(None) == (1, 2)


def test_series_covers_two_days_ahead(tmp_path, requests_mock, monkeypatch):
    requests_mock.get(station.INFO_URL, json=[{"lat": 40.2, "lon": -105.2, "elev": 1535, "site": "Longmont"}])
    requests_mock.get(station.METAR_URL, status_code=204)
    asked = []

    def forecast(model, run, first, last, *_):
        asked.append((model, first, last))
        last = min(last, 18) if run == NOW - timedelta(hours=1) else last
        times = [run + timedelta(hours=fxx) for fxx in range(first, last + 1)]
        return [{"time": int(when.timestamp())} for when in times]

    monkeypatch.setattr(station, "forecast", forecast)
    long = NOW - timedelta(hours=7)
    runs = {"hrrr": [NOW - timedelta(hours=1), long], "gfs": [long]}
    path = station.save_series("KLMO", runs, NOW, tmp_path, tmp_path)
    assert asked == [("hrrr", 1, 18), ("hrrr", 25, 55), ("gfs", 1, 55)]
    series = json.loads(path.read_text())["series"]
    assert series["observed"] == []
    times = [row["time"] for row in series["hrrr"]]
    assert times == list(range(times[0], times[0] + 49 * 3600, 3600))  # no gap, no repeat


def test_unknown_station(tmp_path, requests_mock):
    requests_mock.get(station.INFO_URL, status_code=204)
    with pytest.raises(ValueError, match="does not know the station KXXX"):
        station.save_series("KXXX", {}, NOW, tmp_path, tmp_path)


def test_latest_run_waits_for_every_file(requests_mock):
    gfs, now = models.MODELS["gfs"], datetime(2026, 12, 23, 20, tzinfo=timezone.utc)
    requests_mock.head(ANY, status_code=200)
    # Files can arrive out of order, so one from the middle may be the last.
    late = gfs.rate_url.format(run=now.replace(hour=18), fxx=77) + ".idx"
    requests_mock.head(late, status_code=404)
    assert models.latest_run("gfs", 120, now).hour == 12
    requests_mock.head(late, status_code=200)
    assert models.latest_run("gfs", 120, now).hour == 18


def test_hrrr_runs_are_joined_only_when_they_differ(monkeypatch):
    newest = {1: NOW, 6: NOW.replace(hour=12)}
    monkeypatch.setattr(models, "latest_run", lambda model, hours, now, every=6: newest[every])
    assert station.latest_runs(NOW) == {"hrrr": [NOW, newest[6]], "gfs": [newest[6]]}
    newest[1] = newest[6]
    assert station.latest_runs(NOW)["hrrr"] == [newest[6]]


def test_a_model_without_a_complete_run_is_left_out(monkeypatch, capsys):
    def latest_run(model, hours, now, every=6):
        if model == "gfs":
            raise ValueError("No complete GFS run was found among the last 5")
        return NOW

    monkeypatch.setattr(models, "latest_run", latest_run)
    assert station.latest_runs(NOW) == {"hrrr": [NOW], "gfs": []}
    assert "No complete GFS run" in capsys.readouterr().err


def test_names_are_written_out(requests_mock):
    sites = [
        {"icaoId": "KASW", "site": "Warsaw Muni", "state": "IN"},
        {"icaoId": "KXYZ", "site": "Somewhere Rgnl Arpt", "state": None},
        {"icaoId": "KUNK", "site": "UNK", "state": None},
    ]
    requests_mock.get(station.INFO_URL, json=sites)
    found = station.names([f"K{i:03}" for i in range(201)])
    assert found == {"KASW": "Warsaw Municipal, IN", "KXYZ": "Somewhere Regional Airport"}
    assert requests_mock.call_count == 2
