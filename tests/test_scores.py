import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from wx_models import scores

VALID = datetime(2026, 12, 24, tzinfo=timezone.utc)
SHAPE = scores.ROWS, scores.COLUMNS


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


def record(model, hours_ago, fxx=6, amount=1):
    valid = f"{VALID - timedelta(hours=hours_ago):{scores.TIME}}"
    return {"model": model, "valid": valid, "kind": "amounts", "fxx": fxx, "region": "us",
            "forecast": amount, "observed": 2, "levels": [{"error": 1, "worst": 4}]}  # fmt: skip


def test_summary_adds_up_times_that_both_models_have(tmp_path):
    path = tmp_path / scores.FILE
    assert scores.summarize(path) is None
    rows = [record("hrrr", 0), record("gfs", 0), record("hrrr", 6, amount=3), record("gfs", 6)]
    rows += [record("hrrr", 12), record("gfs", 12, fxx=72)]  # one model, or one length, only
    rows.append(record("hrrr", 24 * 31))  # too long ago
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    summary = scores.summarize(path)
    assert (summary["first"], summary["last"], summary["times"]) == ("20261223_12", "20261224_00", 3)
    amounts = summary["amounts"]["us"]
    assert amounts["hrrr"][6] == {
        "forecast": 4, "observed": 4, "levels": [{"error": 2, "worst": 8}], "times": 2,
    }  # fmt: skip
    assert amounts["gfs"][6]["forecast"] == 2
    assert amounts["gfs"][72]["times"] == 1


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

        def submit(self, function, model, valid, todo, data):
            asked.extend((model, *case) for case in todo)
            good = [case for case in todo if case != ("types", 6) or model == "hrrr"]
            rows = [{"model": model, "valid": f"{valid:{scores.TIME}}", "kind": kind, "fxx": fxx}
                    for kind, fxx in good]  # fmt: skip
            result = rows, ["no reports"] * (len(todo) - len(good))
            return type("Done", (), {"result": staticmethod(lambda: result)})

    monkeypatch.setattr(scores, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(scores, "regions", dict)
    monkeypatch.setattr(scores.mrms, "download_accum", lambda *args: None)
    monkeypatch.setattr(scores.models, "download_accum", lambda *args: None)
    assert not scores.update([VALID], (6,), tmp_path, path)
    assert "Not scored: no reports" in capsys.readouterr().err
    assert len(scores.read(path)) == 3

    asked.clear()
    scores.update([VALID], (6,), tmp_path, path)
    assert asked == [("gfs", "types", 6)]
    assert len(scores.read(path)) == 3


def test_region_outlines():
    regions = scores.regions()

    def at(lat, lon):
        return int((lat - scores.SOUTH) / scores.BOX), int((lon - scores.WEST) / scores.BOX)

    assert regions["us"][at(40.1, -105.1)] and regions["colorado"][at(40.1, -105.1)]
    assert regions["us"][at(41.6, -93.6)] and not regions["colorado"][at(41.6, -93.6)]
    assert not regions["us"][at(45.4, -75.7)]  # Canada
    assert not regions["us"][at(30, -75)]  # ocean
