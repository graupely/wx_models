import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from wx_models import balloons, models, profiles
from wx_models.plot import places_on_map

VALID = datetime(2026, 12, 24, 12, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("metar", "expected"),
    [
        ("KLMO 241155Z AUTO 00000KT M16/M19 A3001 RMK AO2 T11611194", -16.1),
        ("KLMO 241155Z AUTO 00000KT 02/M01 A3001 RMK AO2 T00171006", 1.7),
        ("KLMO 241155Z AUTO 00000KT M02/M03 A3001 RMK AO2", -2),
        ("KLMO 241155Z AUTO 00000KT 03/ A3001", 3),
        ("KLMO 241155Z AUTO 00000KT 1/2SM A3001 RMK AO2", None),
    ],
)
def test_temperature_in_metar(metar, expected):
    assert profiles.temperature_in_metar(metar) == expected


def test_wet_bulb():
    celsius, humidity = np.array([20.0, 5.0, 0.0, -10.0]), np.array([50.0, 40.0, 100.0, 80.0])
    found = profiles.wet_bulb(celsius, humidity, np.full(4, 1013.25))
    # Stull's formula (2011) is a separate fit for this pressure, with errors of up to 0.65.
    fit = (
        celsius * np.arctan(0.151977 * np.sqrt(humidity + 8.313659))
        + np.arctan(celsius + humidity)
        - np.arctan(humidity - 1.676331)
        + 0.00391838 * humidity**1.5 * np.arctan(0.023101 * humidity)
        - 4.686035
    )
    assert found == pytest.approx(fit, abs=0.65)
    assert found[2] == pytest.approx(0, abs=0.01)  # saturated
    # Thinner air cools more.
    assert profiles.wet_bulb(20.0, 50.0, 700.0) < found[0] - 0.5


def test_dewpoint():
    found = profiles.dewpoint(np.array([20.0, 10.0, -5.0, 0.0]), np.array([50.0, 100.0, 80.0, 0.0]))
    assert found[:3] == pytest.approx([9.3, 10.0, -7.9], abs=0.1)
    assert np.isfinite(found[3])


def test_gfs_humidity_is_over_ice_when_cold(made):
    # Air at -30 C that is saturated over ice has 75% of what it can hold over water.
    cold = np.array([-30.0, -10.0, 5.0])
    share = profiles._saturation("gfs", cold) / profiles.vapor_pressure(cold)
    assert share == pytest.approx([0.75, 0.95, 1], abs=0.01)
    assert (profiles._saturation("hrrr", cold) == profiles.vapor_pressure(cold)).all()
    hrrr, gfs = made["KLMO"]["hrrr"], made["KLMO"]["gfs"]
    assert hrrr["temp"] == gfs["temp"] and hrrr["temp"][-1] < -10
    assert gfs["dew"][-1] < hrrr["dew"][-1] - 0.3 and gfs["wet"][-1] < hrrr["wet"][-1]


def test_heights_follow_the_standard_atmosphere():
    pressure = np.array([1013.25, 850, 700, 500])
    celsius = np.array([15, 5.5, -4.6, -21.2])
    found = profiles.heights(celsius, np.zeros(4), pressure)
    assert found == pytest.approx([0, 1457, 3012, 5574], abs=15)


@pytest.mark.parametrize("model", ["hrrr", "gfs"])
def test_download_profile_asks_for_every_level(model, tmp_path, requests_mock):
    levels, ice = {}, "CIMIXR" if model == "hrrr" else "ICMR"
    names = ("TMP", "RH", "CLMR", "RWMR", "SNMR", "GRLE", ice)
    for _, url, wanted in models._profile_files(model):
        url = url.format(run=VALID.replace(hour=6), fxx=6)
        fields = [f"{n}:{p} mb" for p in wanted for n in names]
        fields += ["PRES:surface", "HGT:surface", "TMP:2 m above ground", "DPT:2 m above ground"]
        index = [f"{i}:{i * 10}:d=x:{field}:6 hour fcst:" for i, field in enumerate(fields)]
        requests_mock.get(url + ".idx", text="\n".join(index))
        requests_mock.get(
            url, status_code=206, content=lambda request, _: request.headers["Range"].encode()
        )
        levels[url] = wanted
    paths = models.download_profile(model, VALID, 6, tmp_path)
    assert sorted(level for some in levels.values() for level in some) == list(range(400, 1001, 25))
    # Parts arrive at the same time, but are saved in order.
    starts = [int(part.split(b"-")[0]) for part in paths[0].read_bytes().split(b"bytes=")[1:]]
    assert starts == sorted(starts) and len(starts) == len(levels[next(iter(levels))]) * 7 + 4


def test_places_on_map():
    lats, lons = [40.16, 40.16, 25.8], [-105.16, -90.0, -80.3]
    assert [place is None for place in places_on_map("colorado", lats, lons)] == [False, True, True]
    denver, east, miami = places_on_map("us", lats, lons)
    assert denver[0] < east[0] < miami[0] and denver[1] < miami[1]


@pytest.fixture
def made(tmp_path, monkeypatch):
    """Profiles for four stations over ground at 900 mb and 1000 m, with rain everywhere."""
    lats, lons = np.array([41.0, 40.0]), np.array([-105.0, -104.0, -103.0, -102.0])
    monkeypatch.setattr(
        profiles, "_grid", lambda path: tuple(a.ravel() for a in np.meshgrid(lats, lons, indexing="ij"))
    )

    def fields(paths, points, only=None):
        one = np.ones(len(points))
        found = {(models.PTYPE_FIELDS[c][1], 0): 0 * one for c in models.PTYPE_FIELDS}
        found[models.PTYPE_FIELDS["Rain"][1], 0] = one
        found |= {("sp", 0): 90000 * one, ("2t", 2): 275 * one, ("2d", 2): 273.65 * one}
        found["orog", 0] = np.where(points == 0, 2000.0, 1000.0)
        if only:
            return {("orog", 0): found["orog", 0]}
        for level in (1000, 925, 850, 700):
            found |= {("t", level): (180 + level / 9) * one, ("r", level): 90 * one}
            found |= {(name, level): 1e-4 * one for name in profiles.WATER.values()}
        return found

    monkeypatch.setattr(profiles, "_fields", fields)
    monkeypatch.setattr(models, "download_profile", lambda *args: ["file"])
    rows = [
        ("KMIS", 41.0, -104.0, "15/10", {"Snow"}),
        ("KNEA", 41.0, -103.0, "01/00", {"Rain"}),
        ("KWRM", 41.0, -102.0, "15/10", {"Rain"}),
        ("KDRY", 40.0, -102.0, "00/M01", set()),
    ]
    reports = pd.DataFrame(rows, columns=["station", "lat", "lon", "metar", "types"])
    reports["metar"] = [f"{row[0]} 241155Z {row[3]} A3001" for row in rows]
    monkeypatch.setattr(profiles.asos, "read", lambda *args: reports)
    sites = pd.DataFrame(
        {"id": ["AAA", "BBB", "CCC"], "name": ["A", "B", "C"], "lat": [40.7, 40.0, 40.0],
         "lon": [-105.0, -102.0, -103.0], "height": [1000, 1000, 1000]},
        index=["1", "2", "3"],
    )  # fmt: skip
    sounding = pd.DataFrame({"pressure": [900, 850, 500], "temp": [2.0, -1, -20], "dew": [1.0, -3, -30]})
    monkeypatch.setattr(profiles.balloons, "sites", lambda: sites)
    monkeypatch.setattr(profiles, "names", lambda ids: {"KMIS": "Miss, KS"})
    monkeypatch.setattr(profiles.balloons, "read", lambda *args: {"1": sounding, "2": sounding})
    path = profiles.make(VALID, 6, tmp_path, tmp_path, "KLMO", (40.9, -105.0, 1000))
    profiles.add_names(path)
    return {row["id"]: row for row in json.loads(path.read_text())["stations"]}


def test_stations_are_misses_near_freezing_and_the_airport(made):
    assert set(made) == {"KMIS", "KNEA", "KLMO", "AAA", "BBB"}  # C has no sounding
    assert made["KMIS"]["miss"] and made["KMIS"]["type"] == 2 and made["KMIS"]["hrrr"]["type"] == 1
    assert not made["KNEA"]["miss"]
    # Without a report, its temperature and type are left open.
    assert made["KLMO"]["type"] is None and made["KLMO"]["temp"] is None


def test_gfs_has_a_longer_forecast_between_its_runs():
    assert profiles.leads(VALID, 6) == {"hrrr": 6, "gfs": 6}
    assert profiles.leads(VALID.replace(hour=15), 12) == {"hrrr": 12, "gfs": 15}


def test_stations_have_their_names(made):
    names = {station: row["name"] for station, row in made.items()}
    assert names == {"KMIS": "Miss, KS", "KNEA": None, "KLMO": None, "AAA": "A", "BBB": "B"}


def test_profile_starts_at_the_ground(made):
    profile = made["KLMO"]["gfs"]
    assert profile["ground"] == 1000  # not the closest point, which is 1000 m too high
    assert len(profile["height"]) == 3 and profile["height"][0] == 2  # 1000 and 925 mb are below it
    assert profile["height"] == sorted(profile["height"])
    assert profile["rain"] == profile["ice"] == [None, 0.1, 0.1]
    assert profile["dew"][0] == 0.5  # the model's own at 2 m
    lines = zip(profile["dew"], profile["wet"], profile["temp"], strict=True)
    assert all(dew <= wet <= temp for dew, wet, temp in lines)


def test_soundings_are_shown_at_their_site_and_near_the_airport(made):
    assert made["BBB"]["balloon"]["km"] == 0 and made["BBB"]["type"] is None
    near = made["KLMO"]["balloon"]
    assert near["name"] == "A" and near["km"] == 22
    assert near["height"][0] == 0 and near["height"] == sorted(near["height"])
    assert near["temp"] == [2.0, -1.0, -20.0] and near["dew"][0] < near["wet"][0] < 2
    assert "balloon" not in made["KMIS"]


def test_profiles_are_made_again_when_soundings_change(tmp_path, monkeypatch):
    path = tmp_path / "profiles.json"
    launches = {}
    monkeypatch.setattr(profiles.balloons, "read", lambda *args: launches)

    def finished():
        return profiles.finished(path, VALID, tmp_path)

    def write(version=profiles.VERSION):
        soundings = profiles._fingerprint(profiles._launches(VALID, tmp_path))
        path.write_text(json.dumps({"version": version, "soundings": soundings}))

    assert not finished()
    write(version=1)
    assert not finished()
    write()
    assert finished()
    first, second = balloons.sites().index[:2]
    launches[first] = pd.DataFrame({"pressure": [900, 850], "temp": [2.0, -1], "dew": [1.0, -3]})
    assert not finished()
    write()
    assert finished()
    launches[second] = launches[first]  # a late one
    assert not finished()
    write()
    launches[first] = launches[first].assign(temp=[3.0, -1])  # a correction
    assert not finished()
    launches.clear()  # if they can't be had now, those in the profiles stay
    assert finished()


def test_names_are_looked_up_until_that_works(tmp_path, monkeypatch):
    path = tmp_path / "profiles.json"
    rows = [{"id": "KDEN", "name": None}, {"id": "KXIF", "name": None}, {"id": "AAA", "name": "A"}]
    path.write_text(json.dumps({"named": False, "stations": rows}))

    def fail(ids):
        raise OSError("busy")

    monkeypatch.setattr(profiles, "names", fail)
    with pytest.raises(OSError, match="busy"):
        profiles.add_names(path)
    asked = []
    monkeypatch.setattr(profiles, "names", lambda ids: asked.append(ids) or {"KDEN": "Denver"})
    profiles.add_names(path)
    profiles.add_names(path)
    assert asked == [["KDEN", "KXIF"]]
    assert [row["name"] for row in json.loads(path.read_text())["stations"]] == ["Denver", None, "A"]
