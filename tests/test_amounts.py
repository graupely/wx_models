from datetime import datetime, timezone

import numpy as np
import pytest

from wx_models import amounts
from wx_models.categories import CATEGORIES, FREEZING_RAIN, ICE_PELLETS, RAIN, SNOW

RUN = datetime(2026, 1, 25, tzinfo=timezone.utc)


def hour(**changes):
    """Return one hour at one point: cold, with 10 mm in all and melting air above."""
    now = {"total": 10, "snow": 2, "graupel": 3, "freezing rain": 4, "CRAIN": 0, "CSNOW": 0,
           "CFRZR": 1, "CICEP": 0, "melting": 2000, "ground": 100, "t2m": 270}  # fmt: skip
    now.update({name.replace("_", " "): value for name, value in changes.items()})
    return {name: np.array([[float(value)]]) for name, value in now.items()}


def split(now, freezing_rain=4.0):
    parts = amounts.from_microphysics(now, np.array([[freezing_rain]]))
    return {name: float(part[0, 0]) for name, part in parts.items()}


def test_parts_add_up_to_the_total():
    parts = split(hour())
    assert parts == {RAIN: 1, SNOW: 2, FREEZING_RAIN: 4, ICE_PELLETS: 3, amounts.GRAUPEL: 0}
    assert split(hour(total=8))[RAIN] == 0  # never negative


@pytest.mark.parametrize("change", [{"t2m": 274}, {"melting": 100}])
def test_graupel_is_only_ice_pellets_under_a_warm_layer(change):
    parts = split(hour(**change))
    assert (parts[ICE_PELLETS], parts[amounts.GRAUPEL]) == (0, 3)


def test_flags_share_the_hour():
    now, before = hour(), hour(CFRZR=1, CICEP=1)
    parts = amounts.from_flags(now, before)
    assert parts[FREEZING_RAIN] == pytest.approx(20 / 3)
    assert parts[ICE_PELLETS] == pytest.approx(10 / 3)
    for warm, name in ((270, SNOW), (275, RAIN)):
        parts = amounts.from_flags(hour(CFRZR=0, t2m=warm), None)
        assert {key for key in CATEGORIES if parts[key] > 0} == {name}


def test_run_totals_of_freezing_rain_are_split_into_hours(tmp_path, monkeypatch):
    totals = {1: 1.0, 2: 4.0, 3: 3.9}
    monkeypatch.setattr(
        amounts, "_read", lambda run, fxx, data: hour(freezing_rain=totals[fxx])
    )
    found = [float(way[FREEZING_RAIN][0, 0]) for _, way, _ in amounts.hours(RUN, 3, tmp_path)]
    assert found == [1, 3, 0]
    amounts.add_up(RUN, [2, 3], tmp_path)
    valid = RUN.replace(hour=2)
    assert amounts.read("microphysics", valid, 2, tmp_path)[FREEZING_RAIN] == 4
    assert set(amounts.read("flags", valid, 2, tmp_path)) == set(CATEGORIES)


def test_fields_are_for_one_hour(tmp_path, requests_mock):
    names = amounts._fields(24)
    assert "APCP:surface:23-24 hour acc fcst" in names
    assert "FRZR:surface:0-1 day acc fcst" in names
    url = amounts.models.MODELS["hrrr"].url.format(run=RUN, fxx=24)
    lines = [f"{i}:{i * 4}:d=x:{name}:" for i, name in enumerate(names)]
    requests_mock.get(url + ".idx", text="\n".join(lines))
    requests_mock.get(url, content=b"GRIB", status_code=206)
    assert amounts.download_hour(RUN, 24, tmp_path).read_bytes() == b"GRIB" * len(names)


def test_messages_are_read_in_order(tmp_path, write_grib):
    fields = {"tp": [[1, 2, 3], [4, 5, 6]], "2t": [[7, 8, 9], [1, 1, 1]]}
    write_grib(tmp_path / "x.grib2", fields, np.array([40.0, 39.0]), np.array([250.0, 251.0, 252.0]))
    first, second = amounts.models.read_messages(tmp_path / "x.grib2")
    assert first == pytest.approx(np.array(fields["tp"]))
    assert second[0] == pytest.approx([7, 8, 9], rel=1e-4)
