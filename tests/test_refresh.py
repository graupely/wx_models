import json
import os
from datetime import datetime, timedelta, timezone

import pytest

from wx_models import refresh as module
from wx_models.plot import map_path

NOW = datetime(2026, 12, 23, 20, tzinfo=timezone.utc)
RUN = NOW.replace(hour=12)


def test_past_pairs_cover_one_day():
    pairs = module.past_pairs(NOW)
    assert (NOW.replace(hour=18), 6) in pairs
    assert (NOW.replace(day=22, hour=18), 240) in pairs
    # Every length has the same valid times, but those of GFS alone are further apart.
    times = {fxx: [valid for valid, length in pairs if length == fxx] for _, fxx in pairs}
    assert all(times[fxx] == times[6] for fxx in times if fxx <= 48)
    main = [valid for valid in times[6] if valid.hour % 6 == 0]
    assert len(main) == 5 and all(times[fxx] == main for fxx in times if fxx > 48)
    assert min(times[1]) == NOW.replace(day=22, hour=18)


def test_a_longer_forecast_stands_in_where_no_run_fits():
    maps = module.maps_for([(NOW.replace(hour=15), fxx) for fxx in (1, 3, 48)], observed=True)
    found = [(product, source, fxx) for product, source, _, fxx, region in maps if region == "us"]
    # Totals are named by their hours. The GFS type at 1 and 3 hours is the same map.
    assert sorted(found) == [
        ("accum", "gfs", 1), ("accum", "gfs", 3), ("accum", "gfs", 48),
        ("accum", "hrrr", 1), ("accum", "hrrr", 3),
        ("accum", "mrms", 1), ("accum", "mrms", 3), ("accum", "mrms", 48),
        ("ptype", "gfs", 3), ("ptype", "gfs", 51), ("ptype", "hrrr", 1), ("ptype", "hrrr", 3),
    ]  # fmt: skip


def test_only_times_that_every_run_length_fits_are_scored(tmp_path, no_downloads, monkeypatch):
    scored = []
    monkeypatch.setattr(module.scores, "update", lambda pairs, *args, for_maps=False: scored.append(pairs) or True)
    module.refresh(tmp_path, tmp_path / "output", "KLMO", NOW)
    combined, for_maps = scored
    hours = [valid.hour for valid in dict.fromkeys(valid for valid, _ in combined)]
    assert hours == [18, 0, 6, 12, 18]
    assert len(combined) == 5 * len(module.PAST_LENGTHS)
    assert for_maps == module.past_pairs(NOW - timedelta(hours=1, minutes=15))


def test_ahead_pairs_use_one_run():
    pairs = module.ahead_pairs(RUN, NOW)
    assert pairs[0] == (NOW.replace(hour=22), 10)
    assert all(valid - timedelta(hours=fxx) == RUN for valid, fxx in pairs)
    assert pairs[-1][1] <= module.AHEAD_HOURS


def test_forecast_maps_are_further_apart_after_hrrr_ends():
    hours = {fxx: valid.hour for valid, fxx in module.ahead_pairs(RUN, NOW)}
    assert {hour for fxx, hour in hours.items() if fxx <= 48} == {1, 4, 13, 16, 19, 22}
    assert {hour for fxx, hour in hours.items() if fxx > 48} == {1, 13, 19}  # 6 PM, 6 AM, noon


@pytest.fixture
def no_downloads(monkeypatch):
    """Leave out everything but the bookkeeping."""
    monkeypatch.setattr(module.models, "latest_run", lambda model, hours, now, every=6: RUN)
    for name in ("download_accum", "download_ptype", "download_weather"):
        monkeypatch.setattr(module.models, name, lambda *args: None)
    monkeypatch.setattr(module.mrms, "download_accum", lambda *args: None)
    monkeypatch.setattr(module.wpc, "download", lambda *args: None)
    monkeypatch.setattr(module.asos, "download", lambda *args: None)
    monkeypatch.setattr(module.satellite, "download", lambda *args: None)
    monkeypatch.setattr(module.station, "save_series", lambda *args: None)
    monkeypatch.setattr(module.wind, "update", lambda *args: None)
    monkeypatch.setattr(module.scores, "update", lambda *args, **options: True)
    monkeypatch.setattr(module.profiles, "make", lambda valid, fxx, data, output, *args: module.save(
        module.profiles.path_for(output, valid, fxx),
        f'{{"version":{module.profiles.VERSION},"stations":[]}}'.encode()))  # fmt: skip
    monkeypatch.setattr(module.balloons, "download", lambda *args: None)
    plotted = []

    class Pool:
        def __init__(self, workers):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, plot, item, data, output):
            plotted.append(item)
            path = map_path(output, *item)
            path.parent.mkdir(exist_ok=True)
            path.touch()
            names = ["pressure", "freezing"] if item[0] == "ptype" else ["clouds"]
            if item[2] <= NOW:
                names += ["fronts", "dry"]
            for name in names:
                path.with_name(f"{path.stem}_{name}.png").touch()
            return type("Done", (), {"result": staticmethod(lambda: None)})

    monkeypatch.setattr(module, "ProcessPoolExecutor", Pool)
    return plotted


def test_refresh_keeps_finished_maps_and_removes_old_ones(tmp_path, no_downloads):
    assert module.refresh(tmp_path, tmp_path / "output", "KLMO", NOW)
    first = list(no_downloads)
    assert ("ptype", "hrrr", NOW.replace(hour=18), 6, "colorado") in first
    old = map_path(tmp_path / "output", "accum", "gfs", NOW.replace(day=22, hour=18), 6, "us")
    regional = [old.with_name(f"{old.stem}_{region}.png") for region in ("west", "colorado")]
    assert all(path.exists() for path in (old, *regional))

    no_downloads.clear()
    assert module.refresh(tmp_path, tmp_path / "output", "KLMO", NOW + timedelta(hours=6))
    # Maps of the same run that are still ahead are kept, as are past ones.
    assert no_downloads and not set(no_downloads) & set(first)
    for path in (old, *regional, old.with_name(f"{old.stem}_fronts.png")):
        assert not path.exists()
    assert json.loads((tmp_path / "output" / "forecast.json").read_text())["run"] == "20261223_12"


def test_profiles_are_made_once_for_every_past_time(tmp_path, no_downloads, monkeypatch):
    output = tmp_path / "output"
    module.refresh(tmp_path, output, "KLMO", NOW)
    names = [path.stem for path in sorted(output.glob("profiles_*"))]
    hours = ("22_18", "22_21", *(f"23_{hour:02d}" for hour in range(0, 19, 3)))
    assert names == [f"profiles_202612{end}_f{fxx}" for end in hours for fxx in (12, 6)]
    made = []
    monkeypatch.setattr(module.profiles, "make", lambda valid, fxx, *args: made.append((valid, fxx)))
    module.refresh(tmp_path, output, "KLMO", NOW + timedelta(hours=6))
    times = NOW.replace(hour=21), NOW.replace(day=24, hour=0)
    assert made == [(valid, fxx) for valid in times for fxx in (6, 12)]
    assert not (output / "profiles_20261222_18_f6.json").exists()


def test_a_failed_name_lookup_is_tried_again(tmp_path, no_downloads, monkeypatch, capsys):
    tried = []

    def fail(path):
        tried.append(path)
        raise OSError("no names")

    monkeypatch.setattr(module.profiles, "add_names", fail)
    assert not module.refresh(tmp_path, tmp_path / "output", "KLMO", NOW)
    assert "Skipped: no names" in capsys.readouterr().err
    assert len(set(tried)) == 18
    monkeypatch.setattr(module.profiles, "add_names", tried.append)
    assert module.refresh(tmp_path, tmp_path / "output", "KLMO", NOW)
    assert len(tried) == 36


def test_forecast_maps_are_only_made_again_for_a_new_run(tmp_path, no_downloads, monkeypatch):
    output = tmp_path / "output"
    module.refresh(tmp_path, output, "KLMO", NOW)
    ahead = [item for item in no_downloads if item[2] > NOW]
    no_downloads.clear()
    module.refresh(tmp_path, output, "KLMO", NOW)
    assert ahead and not no_downloads

    lost = next(item for item in ahead if item[0] == "ptype")
    path = map_path(output, *lost)
    path.with_name(f"{path.stem}_freezing.png").unlink()
    module.refresh(tmp_path, output, "KLMO", NOW)
    assert no_downloads == [lost]

    no_downloads.clear()
    newer = RUN + timedelta(hours=6)
    monkeypatch.setattr(module.models, "latest_run", lambda model, hours, now, every=6: newer)
    module.refresh(tmp_path, output, "KLMO", NOW)
    assert {item[2] for item in no_downloads} >= {item[2] for item in ahead}


def no_run(model, hours, now, every=6):
    raise ValueError(f"No complete {model} run")


def test_without_a_new_run_the_forecast_maps_are_kept(tmp_path, no_downloads, monkeypatch, capsys):
    output = tmp_path / "output"
    module.refresh(tmp_path, output, "KLMO", NOW)
    ahead = next(item for item in no_downloads if item[2] > NOW + timedelta(hours=12))
    past = map_path(output, "accum", "mrms", NOW.replace(hour=18), 6, "us")
    past.unlink()
    monkeypatch.setattr(module.models, "latest_run", no_run)
    no_downloads.clear()
    assert not module.refresh(tmp_path, output, "KLMO", NOW)
    assert past.exists() and map_path(output, *ahead).exists()
    assert {source for _, source, *_ in no_downloads} == {"mrms"}
    assert json.loads((output / "forecast.json").read_text())["run"] == "20261223_12"
    assert "Skipped: no new forecast maps" in capsys.readouterr().err


def test_first_refresh_without_a_run_makes_past_maps(tmp_path, no_downloads, monkeypatch):
    monkeypatch.setattr(module.models, "latest_run", no_run)
    assert not module.refresh(tmp_path, tmp_path / "output", "KLMO", NOW)
    assert no_downloads and all(valid <= NOW for _, _, valid, _, _ in no_downloads)
    assert not (tmp_path / "output" / "forecast.json").exists()


def test_one_failure_does_not_stop_the_rest(tmp_path, no_downloads, monkeypatch, capsys):
    def fail(*args):
        raise ValueError("no reports")

    monkeypatch.setattr(module.asos, "download", fail)
    assert not module.refresh(tmp_path, tmp_path / "output", "KLMO", NOW)
    assert no_downloads
    assert "Skipped: no reports" in capsys.readouterr().err


def test_chart_failure_keeps_the_old_chart(tmp_path, no_downloads, monkeypatch, capsys):
    def fail(*args):
        raise ValueError("no reports")

    monkeypatch.setattr(module.station, "save_series", fail)
    assert not module.refresh_chart(tmp_path, tmp_path, "KLMO", NOW)
    assert "Skipped: no reports" in capsys.readouterr().err
    assert not no_downloads  # maps are left alone


@pytest.mark.parametrize(
    ("product", "source", "missing"),
    [
        ("ptype", "gfs", "_pressure.png"),
        ("ptype", "gfs", "_fronts.png"),
        ("ptype", "gfs", "_dry.png"),
        ("accum", "mrms", "_clouds.png"),
        ("accum", "gfs", "_clouds.png"),
    ],
)
def test_a_past_map_that_lacks_something_is_made_again(
    product, source, missing, tmp_path, no_downloads
):
    item = (product, source, NOW.replace(hour=18), 6, "us")
    module.refresh(tmp_path, tmp_path / "output", "KLMO", NOW)
    path = map_path(tmp_path / "output", *item)
    no_downloads.clear()
    path.with_name(path.stem + missing).unlink()
    module.refresh(tmp_path, tmp_path / "output", "KLMO", NOW)
    assert item in no_downloads


def test_only_old_downloads_are_deleted(tmp_path):
    old = (NOW - timedelta(days=2)).timestamp()
    names = ["hrrr_point_20261221_12z_f001.grib2", "wpc_20261221_12z.txt", "asos_20261221_12z.csv"]
    names.append("goes_mask_20261221_12z.nc")
    for name in [*names, "my_notes.csv"]:
        (tmp_path / name).touch()
        os.utime(tmp_path / name, (old, old))
    new = tmp_path / "mrms_accum_20261223_18z_06h.grib2"
    new.touch()
    os.utime(new, (NOW.timestamp(), NOW.timestamp()))
    assert module.remove_downloads(tmp_path, 1, NOW) == 4
    assert {path.name for path in tmp_path.iterdir()} == {"my_notes.csv", new.name}


def test_past_maps_of_the_west_stop_where_hrrr_does():
    pairs = [(NOW.replace(hour=18), 48), (NOW.replace(hour=18), 72)]
    longest = {
        (region, observed): max(item[3] for item in module.maps_for(pairs, observed) if item[4] == region)
        for region in ("us", "west")
        for observed in (True, False)
    }
    assert longest == {("us", True): 72, ("us", False): 72, ("west", True): 48, ("west", False): 72}
