from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from wx_models import compare, reports
from wx_models.categories import CATEGORIES
from wx_models.mrms import MM_PER_INCH

END = datetime(2026, 1, 25, 13, tzinfo=timezone.utc)


def write(folder, *metars):
    rows = ["station,valid,lat,lon,metar"]
    for metar in metars:
        station, time = metar.split()[:2]
        when = f"2026-01-{time[:2]}T{time[2:4]}:{time[4:6]}:00+00:00"
        rows.append(f"{station},{when},35,-90,{metar}")
    (folder / "asos_all_reports.csv").write_text("\n".join(rows))
    return reports.hourly(folder).set_index(["station", "end"])


def test_reports_hold_until_the_next(tmp_path):
    found = write(
        tmp_path,
        "KAAA 251153Z -SN RMK AO2 P0001",
        "KAAA 251230Z -FZRAPL RMK AO2",
        "KAAA 251253Z PL RMK AO2 P0010 I1005",
    )
    row = found.loc[("KAAA", pd.Timestamp(END))]
    assert row["Snow"] == 30
    assert row["Freezing Rain"] == 11.5
    assert row["Ice Pellets"] == 11.5 + 7
    assert row["amount"] == pytest.approx(2.54)
    assert row["ice"] == pytest.approx(1.27)
    assert row["staffed"]


def test_automated_and_unknown_reports(tmp_path):
    found = write(tmp_path, "KAAA 251200Z AUTO UP RMK AO2", "KAAA 251253Z AUTO 10SM RMK AO2")
    row = found.loc[("KAAA", pd.Timestamp(END))]
    assert not row["staffed"]
    assert row["Unknown"] == 53
    assert row[list(CATEGORIES)].sum() == 0
    assert np.isnan(row["amount"])


def stations(*rows):
    columns = ["station", "lat", "lon", "staffed", "Rain", "Snow", "Freezing Rain",
               "Ice Pellets", "Unknown"]  # fmt: skip
    return pd.DataFrame(rows, columns=columns)


def test_automated_stations_are_left_out_near_ice():
    hour = stations(
        ("ICY", 35, -90, True, 0, 0, 0, 60, 0),
        ("NEAR", 36, -90, False, 0, 60, 0, 0, 0),
        ("FAR", 40, -90, False, 0, 60, 0, 0, 0),
    )
    assert reports.reliable(hour)["station"].tolist() == ["ICY", "FAR"]
    shares = reports.shares(hour, np.array([35.0, 40.0, 20.0]), np.array([-90.0, -90.0, -90.0]))
    assert shares[CATEGORIES.index("Ice Pellets")][:2] == pytest.approx([1, 0])
    assert shares[CATEGORIES.index("Snow")][:2] == pytest.approx([0, 1])
    assert np.isnan(shares[:, 2]).all()


def test_estimate_keeps_all_of_mrms(tmp_path, monkeypatch):
    lats, lons = 35 - np.arange(6) * 0.04, -90 + np.arange(9) * 0.04
    inches = np.full((6, 9), 0.5)
    monkeypatch.setattr(reports.mrms, "read_accum", lambda *args: (lats, lons, inches))
    for hour, types in ((12, (0, 30, 30, 0)), (13, None)):
        rows = [("AAA", 35, -90, True, *types, 0)] if types else []
        reports.estimate_hour(END.replace(hour=hour), stations(*rows), tmp_path)
    _, _, parts = reports.read_estimate(END, 2, tmp_path)
    assert parts["Snow"] == pytest.approx(np.full((6, 9), 0.25 * MM_PER_INCH))
    assert parts["Freezing Rain"] == pytest.approx(parts["Snow"])
    assert parts["Unknown"] == pytest.approx(inches * MM_PER_INCH)


def test_only_hours_with_a_working_gauge_are_compared():
    hour = stations(
        ("AAA", 35, -90, True, 0, 30, 30, 0, 0),  # shared by two types
        ("AAA", 35, -90, True, 0, 0, 0, 0, 0),  # dry
        ("BBB", 35, -90, True, 0, 60, 0, 0, 0),  # no amount
        ("CCC", 35, -90, False, 0, 60, 0, 0, 0),  # no observer
        ("DDD", 35, -90, True, 0, 60, 0, 0, 0),  # a broken gauge
    ).assign(amount=[2.0, np.nan, np.nan, 1.0, 100.0], mrms=[4.0, 0, 1, 1, 5])
    found = compare.usable(hour)
    assert found["station"].tolist() == ["AAA", "AAA"]
    assert found["Snow"].tolist() == [1, 0]
    assert found["mrms Freezing Rain"].tolist() == [2, 0]


def test_overlap():
    shape = (round((compare.NORTH - compare.SOUTH) / compare.BOX), 1)
    ones, half = np.ones(shape), np.zeros(shape)
    half[::2] = 1
    observed = dict.fromkeys(CATEGORIES, ones) | {"Rain": np.zeros(shape)}
    found = compare.overlap(observed, dict.fromkeys(CATEGORIES, half))
    assert found["Rain"] is None
    assert found["Snow"] == pytest.approx(2 / 3, abs=0.01)
