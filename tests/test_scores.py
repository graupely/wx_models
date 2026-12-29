import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from wx_models import scores

VALID = datetime(2026, 12, 24, tzinfo=timezone.utc)
SHAPE = scores.ROWS, scores.COLUMNS
REGIONS_AT_6 = scores._regions_for(6, for_maps=False)


@pytest.fixture(autouse=True)
def no_ground(monkeypatch):
    monkeypatch.setattr(scores.models, "download_ground", lambda *args: None)


def one_box(row, column, amount=1.0):
    field = np.zeros(SHAPE)
    field[row, column] = amount
    return field


def skill(level):
    return 1 - level["error"] / level["worst"]


def test_to_boxes():
    lats, lons = np.array([24.05, 24.2, 24.3, 24.3, 10]), np.full(5, -124.9)
    boxes = scores.to_boxes(lats, lons, np.array([1.0, 3.0, 5.0, np.nan, 9.0]))
    assert boxes[0, 0] == 2
    assert np.isnan(boxes[1, 0])  # one value is missing
    assert np.isnan(boxes[2, 0])  # no points


def test_near_misses_get_partial_credit():
    masks = {"us": np.ones(SHAPE, dtype=bool)}
    observed = one_box(50, 100)
    results = [
        scores.score_amounts(one_box(50, 100 + shift), observed, masks)["us"]
        for shift in (0, 1, 3, 5)
    ]
    # Neighborhoods of 5 x 5 boxes that are moved by 1 share 4 of 5 columns, and so on.
    assert [skill(result["levels"][3]) for result in results] == pytest.approx(
        [1, 0.8, 0.4, 0], abs=0.01
    )
    assert results[1]["forecast"] == results[1]["observed"] > 0


def test_amounts_count_only_known_boxes_in_the_region():
    us = np.ones(SHAPE, dtype=bool)
    west = us.copy()
    west[:, 118:] = False
    observed, forecast = one_box(50, 10, 0.2), one_box(50, 10, 0.6) + one_box(50, 200, 5)
    observed[50, 11] = np.nan
    forecast[50, 11] = 9
    found = scores.score_amounts(forecast, observed, {"us": us, "west": west})
    assert found["west"]["forecast"] / found["west"]["observed"] == pytest.approx(3, rel=0.01)
    assert [level["forecast"] for level in found["west"]["levels"]] == [1, 1, 1, 0]
    assert [level["observed"] for level in found["west"]["levels"]] == [1, 1, 0, 0]
    assert found["us"]["levels"][3]["forecast"] == 1


def test_cases_give_gfs_short_amounts_but_no_types():
    assert scores.cases("gfs", VALID, (1, 6)) == [("amounts", 1), ("amounts", 6), ("types", 6)]
    assert scores.cases("hrrr", VALID, (1, 72)) == [("amounts", 1), ("types", 1)]


def test_miss_is_averaged_where_either_had_precipitation():
    forecast, observed = one_box(50, 100, 0.5), one_box(50, 101, 0.3)
    observed += one_box(20, 20, 0.004)  # too little to count
    found = scores.score_amounts(forecast, observed, {"us": np.ones(SHAPE, dtype=bool)})["us"]
    assert found["miss"] / found["wet"] == pytest.approx(0.4, abs=0.001)


def test_maps_are_scored_with_the_forecasts_they_show():
    between = VALID - timedelta(hours=3)
    assert scores.cases("gfs", between, (1, 3, 24), for_maps=True) == [
        ("amounts", 1), ("amounts", 3), ("amounts", 24), ("types", 3), ("types", 27),
    ]  # fmt: skip
    assert scores.cases("hrrr", between, (48,), for_maps=True) == []
    assert scores._hours(24, for_maps=True) == 24
    assert scores._hours(24, for_maps=False) == 6


def record(model, hours_ago, fxx=6, amount=1, error=1):
    valid = f"{VALID - timedelta(hours=hours_ago):{scores.TIME}}"
    level = {"error": error, "worst": 4, "forecast": 25, "observed": 25}
    return {"model": model, "valid": valid, "kind": "amounts", "fxx": fxx, "region": "us",
            "forecast": amount, "observed": 2, "miss": 3, "wet": 6, "levels": [level]}  # fmt: skip


def types(model, hours_ago, rain_right, rain_reports=10):
    counts = np.zeros((5, 5), dtype=int)
    counts[1, 1], counts[1, 0], counts[0, 1] = rain_right, rain_reports - rain_right, 10
    return {**record(model, hours_ago), "kind": "types", "counts": counts.tolist()}


def summarize(tmp_path, rows):
    path = tmp_path / scores.FILE
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return scores.summarize(path)


def test_summary_adds_up_times_that_both_models_have(tmp_path):
    assert scores.summarize(tmp_path / scores.FILE) is None
    rows = [record("hrrr", 0), record("gfs", 0), record("hrrr", 6, amount=3), record("gfs", 6)]
    rows += [record("hrrr", 12), record("gfs", 12, fxx=72)]  # one model, or one length, only
    rows.append(record("hrrr", 24 * 31))  # too long ago
    summary = summarize(tmp_path, rows)
    assert (summary["first"], summary["last"], summary["times"]) == ("20261223_12", "20261224_00", 3)
    assert summary["days"] == 1  # what fell by 00 UTC belongs to the day before
    amounts = summary["amounts"]["us"]
    assert amounts["hrrr"][6] == {
        "times": 2,
        "total": [{"cases": 50, "days": 1, "value": 1}],
        "placement": [{"cases": 50, "days": 1, "value": 0.75, "better": False}],
    }
    assert amounts["gfs"][6]["total"][0]["value"] == 0.5
    assert amounts["gfs"][72]["times"] == 1


def test_summary_of_types(tmp_path):
    found = summarize(tmp_path, [types("hrrr", 0, 8), types("hrrr", 6, 6)])["types"]["us"]
    assert found["hrrr"][6]["caught"][0]["value"] == 0.7
    assert found["hrrr"][6]["right"][0]["value"] == round(14 / 34, 4)
    assert found["hrrr"][6]["caught"][1]["value"] is None  # no snow
    assert found["hrrr"][6]["counts"][1][1] == 14
    found = summarize(tmp_path, [types("hrrr", 0, 8)])["types"]["us"]
    assert found["hrrr"][6]["caught"][0]["value"] is None  # only 10 reports


def steady(model, hours_ago, right, forecast):
    rain = {"right": right, "forecast": forecast, "reported": 20}
    return {**types(model, hours_ago, 15, 20), "steady_rain": rain}


def test_steady_rain_is_scored_beside_all_rain(tmp_path):
    rows = [steady("hrrr", 0, 12, 24), steady("gfs", 0, 10, 40), types("hrrr", 6, 15, 20)]
    rows += [steady("hrrr", 12, 20, 20), types("gfs", 12, 15, 20), types("gfs", 6, 15, 20)]
    found = summarize(tmp_path, rows)["types"]["us"]
    hrrr, gfs = found["hrrr"][6], found["gfs"][6]
    # The older ones lack it, and HRRR gets no credit for a time that GFS was scored without it.
    assert (hrrr["times"], hrrr["steady_times"], gfs["steady_times"]) == (3, 1, 1)
    assert (hrrr["steady_caught"][0]["value"], hrrr["steady_right"][0]["value"]) == (0.6, 0.5)
    assert (gfs["steady_caught"][0]["value"], gfs["steady_right"][0]["value"]) == (0.5, 0.25)
    assert hrrr["caught"][0]["value"] == 0.75


def test_very_light_rain_is_left_out():
    lats, lons = np.meshgrid([40.0, 41.0], [-105.0, -104.0], indexing="ij")
    flags = {name: np.zeros((2, 2), dtype=bool) for name in scores.models.PTYPE_FIELDS}
    flags["Rain"][:] = True
    flags["Snow"][1, 1] = True  # a mix counts as snow
    rain, dry = frozenset({"Rain"}), frozenset()
    stations = pd.DataFrame(
        {"lat": lats.ravel(), "lon": lons.ravel(), "types": [rain, rain, dry, dry]}
    )
    rate = np.array([[0.3, 0.1], [0.25, 5]])
    found = scores.score_steady_rain(flags, rate, scores.GridMatcher(lats, lons), stations)
    assert found == {"right": 1, "forecast": 2, "reported": 2}
    assert flags["Rain"].all()  # the other scores still use it


def test_scores_of_single_forecasts(tmp_path):
    path = tmp_path / scores.MAPS_FILE
    assert scores.cards(path) == {}
    dry = record("gfs", 0)
    dry["levels"] = [{**dry["levels"][0], "observed": 3}]  # too few boxes to judge
    rows = [record("hrrr", 0), dry, types("hrrr", 0, 15, 20)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    found = scores.cards(path)["us"]
    assert found["amounts"]["hrrr"]["20261224_00"][6] == [0.5, 0.75, 0.5]
    assert found["amounts"]["gfs"]["20261224_00"][6] == [None, None, None]
    assert found["types"]["hrrr"]["20261224_00"][6][0] == 0.75

    each = summarize(tmp_path, [*rows, record("hrrr", 12), record("gfs", 12, amount=4)])["each"]
    assert each["valids"] == ["20261223_12", "20261224_00"]
    assert each["amounts"]["us"]["hrrr"][6] == [[0.5, 0.75], [0.5, 0.75]]
    assert each["amounts"]["us"]["gfs"][6] == [[2, 0.75], None]
    assert each["types"]["us"]["hrrr"][6] == [None, [0.5, None, None, None]]  # 15 of 30


def test_ranges_need_enough_days_with_the_event(tmp_path):
    def score(wet, dry):
        rows = [types("hrrr", 24 * day, 5 + day % 3) for day in range(wet)]
        rows += [types("hrrr", 24 * (wet + day), 0, 0) for day in range(dry)]
        return summarize(tmp_path, rows)["types"]["us"]["hrrr"][6]["caught"][0]

    assert "low" not in score(9, 5)
    found = score(10, 5)
    assert found["low"] < found["value"] < found["high"]


def test_better_compares_the_same_days(tmp_path):
    # Days differ far more than the models do, so the ranges overlap.
    errors = np.random.default_rng(1).uniform(0.5, 3, 12)
    steady = [record("hrrr", 24 * i, error=error) for i, error in enumerate(errors)]
    steady += [record("gfs", 24 * i, error=error * 1.1) for i, error in enumerate(errors)]
    found = summarize(tmp_path, steady)["amounts"]["us"]
    hrrr, gfs = (found[model][6]["placement"][0] for model in ("hrrr", "gfs"))
    assert hrrr["low"] < gfs["value"] < hrrr["value"]
    assert hrrr["better"] and not gfs["better"]
    # A lead that changes sides from day to day is not one.
    mixed = [record("hrrr", 24 * i, error=error) for i, error in enumerate(errors)]
    mixed += [record("gfs", 24 * i, error=error * (1.3 if i % 2 else 0.75))
              for i, error in enumerate(errors)]  # fmt: skip
    found = summarize(tmp_path, mixed)["amounts"]["us"]
    assert not any(found[model][6]["placement"][0]["better"] for model in ("hrrr", "gfs"))


def test_update_keeps_old_scores_and_tries_failures_again(tmp_path, monkeypatch, capsys):
    path = tmp_path / scores.FILE
    asked = []

    class Pool:
        def __init__(self, workers):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, function, model, valid, todo, data, for_maps):
            asked.extend((model, *case) for case in todo)
            good = [case for case in todo if case != ("types", 6) or model == "hrrr"]
            rows = [{"model": model, "valid": f"{valid:{scores.TIME}}", "kind": kind, "fxx": fxx,
                     "region": region} for kind, fxx in good for region in REGIONS_AT_6]  # fmt: skip
            result = rows, ["no reports"] * (len(todo) - len(good))
            return type("Done", (), {"result": staticmethod(lambda: result)})

    monkeypatch.setattr(scores, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(scores, "regions", dict)
    monkeypatch.setattr(scores.mrms, "download_accum", lambda *args: None)
    monkeypatch.setattr(scores.models, "download_accum", lambda *args: None)
    assert not scores.update([(VALID, 6)], tmp_path, path)
    assert "Not scored: no reports" in capsys.readouterr().err
    assert len(scores.read(path)) == 3 * len(REGIONS_AT_6)

    asked.clear()
    scores.update([(VALID, 6)], tmp_path, path)
    assert asked == [("gfs", "types", 6)]
    assert len(scores.read(path)) == 3 * len(REGIONS_AT_6)


def test_region_outlines():
    regions = scores.regions()

    def at(lat, lon):
        return int((lat - scores.SOUTH) / scores.BOX), int((lon - scores.WEST) / scores.BOX)

    assert regions["us"][at(40.1, -105.1)] and regions["colorado"][at(40.1, -105.1)]
    assert regions["us"][at(41.6, -93.6)] and not regions["colorado"][at(41.6, -93.6)]
    assert regions["west"][at(47.6, -122.1)] and regions["west"][at(40.1, -105.1)]
    assert not regions["west"][at(41.1, -101.7)] and not regions["west"][at(49.5, -120)]
    assert not regions["us"][at(45.4, -75.7)]  # Canada
    assert not regions["us"][at(30, -75)]  # ocean


def test_scores_of_maps_are_kept_as_long_as_the_maps(tmp_path, monkeypatch):
    path = tmp_path / scores.MAPS_FILE
    path.write_text("".join(json.dumps(record("hrrr", hours)) + "\n" for hours in (0, 24)))
    monkeypatch.setattr(scores, "cases", lambda *args: [])
    scores.update([(VALID, 6)], tmp_path, path, for_maps=True)
    assert scores.cards(path)["us"]["amounts"]["hrrr"].keys() == {"20261224_00"}


def test_gaps_are_times_that_can_no_longer_be_scored(tmp_path, monkeypatch, capsys):
    rows = [record("hrrr", hours) for hours in (0, 6, 24, 30, 48, 54)]  # 12 and 18 may still come
    rows += [record("gfs", hours) for hours in (0, 24, 30, 36, 42, 48, 54)]
    rows.append(record("gfs", 30, fxx=240))  # new since then, so not missing before
    missing = {"20261222_06": [("hrrr", "amounts", 6)], "20261222_12": [("hrrr", "amounts", 6)]}
    assert scores.gaps(rows) == missing
    assert scores.gaps([]) == {}
    assert min(scores.gaps([record("hrrr", 24 * 40), record("hrrr", 0)])) == "20261124_00"  # 30 days
    assert summarize(tmp_path, rows)["gaps"] == list(missing)

    monkeypatch.setattr(scores, "cases", lambda *args: [])
    assert scores.update([(VALID, 6)], tmp_path, tmp_path / scores.FILE)  # no reason to fail
    assert "Gap in the scores: 20261222_06z lacks 1\n" in capsys.readouterr().err


def test_only_scores_made_the_same_way_are_added_up(tmp_path, monkeypatch):
    rows = [record("hrrr", 0), {**record("hrrr", 6, amount=9), "version": 1}]
    assert summarize(tmp_path, rows)["times"] == 2  # the first ones have no version
    monkeypatch.setattr(scores, "VERSION", 2)
    assert summarize(tmp_path, rows) is None
    found = summarize(tmp_path, [*rows, {**record("hrrr", 0, amount=4), "version": 2}])
    assert found["amounts"]["us"]["hrrr"][6]["times"] == 1
    assert found["amounts"]["us"]["hrrr"][6]["total"][0]["value"] == 2


def test_a_new_version_scores_again_and_keeps_the_old_ones(tmp_path, monkeypatch):
    path = tmp_path / scores.FILE
    rows = [{**record("hrrr", 0), "region": region} for region in REGIONS_AT_6]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(scores, "cases", lambda model, *args: [("amounts", 6)] * (model == "hrrr"))
    monkeypatch.setattr(scores, "regions", dict)
    monkeypatch.setattr(scores.mrms, "download_accum", lambda *args: None)
    monkeypatch.setattr(scores.models, "download_accum", lambda *args: None)
    assert scores.update([(VALID, 6)], tmp_path, path)  # it is there
    monkeypatch.setattr(scores, "VERSION", 2)
    assert not scores.update([(VALID, 6)], tmp_path, path)  # there is no data to score it with
    assert scores.read(path) == rows


def test_a_new_region_is_added_to_times_that_have_scores(tmp_path, monkeypatch):
    path = tmp_path / scores.FILE
    old = {**record("hrrr", 0, amount=7), "fxx": 6}
    path.write_text(json.dumps(old) + "\n")
    new = [{**record("hrrr", 0), "region": region} for region in REGIONS_AT_6]

    class Pool:
        def __init__(self, workers): ...
        def __enter__(self): return self
        def __exit__(self, *args): ...
        def submit(self, *args):
            return type("Done", (), {"result": staticmethod(lambda: (new, []))})

    monkeypatch.setattr(scores, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(scores, "cases", lambda model, *args: [("amounts", 6)] * (model == "hrrr"))
    monkeypatch.setattr(scores.mrms, "download_accum", lambda *args: None)
    monkeypatch.setattr(scores.models, "download_accum", lambda *args: None)
    assert scores.update([(VALID, 6)], tmp_path, path)
    assert scores.read(path) == [old, *new[1:]]  # what was there stays as it was


def test_bands_of_the_west_are_scored_apart(tmp_path, monkeypatch):
    lons, lats = scores._centers()
    meters = np.where(lons < -110, 100.0, 2000.0)
    monkeypatch.setattr(scores.models, "read_ground", lambda data: (lats, lons, meters))
    stations = pd.DataFrame(
        {"lat": [44, 44, 44], "lon": [-123, -109, -90], "types": [frozenset({"Rain"})] * 3}
    )
    split = scores._Bands(tmp_path)
    at = split.stations(stations)
    found = {name: where.tolist() for name, where in at.items() if where.any()}
    assert found["west_height_0"] == found["west_coast_1"] == [True, False, False]
    assert found["west_height_3"] == found["west_coast_4"] == [False, True, False]
    west = scores.regions()["west"]
    for kind in ("height", "coast"):  # each box of the West is in one band
        parts = [boxes for name, boxes in split.boxes.items() if kind in name]
        assert (np.sum(parts, axis=0) == west).all()

    rows = [record("hrrr", 0), {**record("hrrr", 0), "region": "west_height_0"}]
    summary = summarize(tmp_path, rows)
    assert "west_height_0" in summary["amounts"] and summary["each"]["amounts"].keys() == {"us"}


def test_areas_are_added_up_and_have_single_forecasts(tmp_path):
    rows = [{**record("hrrr", 0), "region": region} for region in ("us", "area_south")]
    summary = summarize(tmp_path, rows)
    assert summary["amounts"]["area_south"] == summary["amounts"]["us"]
    assert summary["each"]["amounts"]["area_south"] == summary["each"]["amounts"]["us"]
    assert {area["name"] for area in summary["map"]["areas"]} == set(scores.areas.NAMES)


def test_a_missing_ground_height_leaves_the_other_scores(tmp_path, monkeypatch):
    def missing(data):
        raise FileNotFoundError("no ground")

    zeros = np.zeros(SHAPE)
    lons, lats = scores._centers()
    monkeypatch.setattr(scores.models, "read_ground", missing)
    monkeypatch.setattr(scores.models, "read_accum", lambda *args: (lats, lons, zeros))
    monkeypatch.setattr(scores.mrms, "read_accum", lambda *args: (lats[:, 0], lons[0], zeros))
    records, problems = scores._score("hrrr", VALID, [("amounts", 6)], tmp_path)
    assert [row["region"] for row in records] == [*scores.REGIONS, *scores.areas.NAMES]
    assert len(problems) == 1 and "no ground" in problems[0]
