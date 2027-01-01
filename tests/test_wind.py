import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from wx_models import wind

NOW = datetime(2026, 12, 23, 13, 20, tzinfo=timezone.utc)
HOUR = NOW.replace(minute=0)


def row(hours_ago, observed, hrrr, gfs=(10, 180)):
    when = int((HOUR - timedelta(hours=hours_ago)).timestamp())
    return {"time": when, "observed": list(observed), "hrrr": [list(hrrr)] * 4, "gfs": [list(gfs)] * 4}


def test_every_hour_has_one_forecast_7_to_12_hours_ahead():
    lengths = [wind._length(HOUR.replace(hour=hour)) for hour in range(24)]
    assert {*lengths} == set(range(7, 13))
    for hour, length in enumerate(lengths):
        assert (hour - length) % 6 == 0


def test_the_report_closest_to_the_hour_is_used():
    hour = int(HOUR.timestamp())
    reports = [
        {"time": hour - 300, "wind": 11.5, "dir": 190},
        {"time": hour + 900, "wind": 23, "dir": 200},
        {"time": hour, "wind": None, "dir": None},
    ]
    assert wind.reported(reports, hour) == [10, 190]
    assert wind.reported(reports[1:], hour) == [20, 200]
    assert wind.reported(reports, hour + 7200) is None


def test_summary():
    # Half the hours are calm at the airport, where HRRR has 2 knots, which counts as calm too.
    rows = [row(n, (10, 360), (16, 40)) if n % 2 else row(n, (0, None), (2, 90)) for n in range(48)]
    found = wind.summarize(rows[::-1])
    assert (found["hours"], found["compared"]) == (48, 24)
    assert found["observed"]["mean"] == 5.8  # 5 knots
    assert found["observed"]["calm"] == found["hrrr"]["calm"] == 0.5
    assert found["observed"]["from"][0] == 0.5
    assert found["hrrr"]["from"][1] == 0.5
    assert found["hrrr"]["points"][0] == {"mean": 9.2, "miss": 3.5, "right": 1}
    assert found["gfs"]["points"][0]["right"] == 0  # from the south instead of the north
    assert sum(hour is not None for hour in found["observed"]["by_hour"]) == 24
    assert wind.summarize(rows[:10]) is None


def test_opposite_winds_are_not_steady():
    both = wind._mean_wind(np.array([10.0, 10, 0]), np.array([90.0, 270, np.nan]))
    assert both[0] == 7.7 and both[2] == 0
    assert wind._mean_wind(np.array([10.0, 10]), np.array([350.0, 10]))[1:] == [0, 0.98]


def test_update_adds_only_missing_hours(tmp_path, monkeypatch, write_grib):
    lats, lons = np.array([41.0, 40]), np.array([254.0, 255])
    asked = []

    def files(model, valid, fxx, data, fields):
        path = data / f"{model}_{len(fields)}_{valid:%Y%m%d%H}.grib2"
        write_grib(path, {name: np.full((2, 2), value) for name, value in fields.items()}, lats, lons)
        return path

    def download(model, valid, fxx, data):
        asked.append((model, valid))
        return files(model, valid, fxx, data, {"10u": 0, "10v": 5.14444})

    monkeypatch.setattr(wind.station, "place", lambda airport: (40.2, -105.2, 1535, "Longmont"))
    monkeypatch.setattr(wind.models, "download_wind", download)

    def terrain(model, run, data):
        assert run.hour % 6 == 0  # when GFS starts
        return [files(model, run, 1, data, {"orog": 1500})]

    monkeypatch.setattr(wind.models, "download_terrain", terrain)
    reports = [{"time": int((HOUR - timedelta(hours=n, minutes=5)).timestamp()), "wind": 11.5, "dir": 170}
               for n in range(60) if n != 3]  # fmt: skip
    monkeypatch.setattr(wind.station, "observations", lambda airport, hours: reports)

    old = row(24 * 400, (1, 1), (1, 1))
    wind.rows_path(tmp_path, "KLMO").write_text(json.dumps(old) + "\n")
    summary = json.loads(wind.update("KLMO", NOW, tmp_path, tmp_path).read_text())
    assert len(asked) == 2 * 59  # not the hour without a report
    assert summary["periods"]["30"]["hours"] == 59  # not the one of over a year ago
    assert summary["periods"]["30"]["gfs"]["points"][0] == {"mean": 11.5, "miss": 0, "right": 1}
    first = summary["points"]["hrrr"][0]
    assert first["height"] == 1500 and first["km"] == pytest.approx(28, abs=1)
    assert first["toward"] == pytest.approx(143, abs=3)
    saved = [json.loads(line) for line in wind.rows_path(tmp_path, "KLMO").read_text().splitlines()]
    assert saved == sorted(saved, key=lambda row: row["time"])
    # Grid north in HRRR is turned from true north here.
    assert saved[0]["hrrr"][0] == [10, 180] and saved[0]["gfs"][0] == [10, 180]

    wind.update("KLMO", NOW, tmp_path, tmp_path)
    assert len(asked) == 2 * 59
