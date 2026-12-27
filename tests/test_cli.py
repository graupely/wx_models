from datetime import datetime, timedelta, timezone

import pytest

from wx_models import asos, cli
from wx_models.models import MODELS
from wx_models.mrms import file_url

VALID = datetime(2026, 1, 25, 18, tzinfo=timezone.utc)
RUN = VALID - timedelta(hours=6)


def wanted(*options):
    return cli.maps(cli.build_parser().parse_args(["plot", *options]))


def run(command, tmp_path, *options):
    return cli.main([command, "--valid", "2026-01-25T18", "--data", str(tmp_path), *options])


@pytest.mark.parametrize("hours", ["0", "-1", "1.5"])
def test_forecast_length_must_be_positive(hours, capsys):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["plot", f"--fxx={hours}"])
    assert "whole number above 0" in capsys.readouterr().err


def test_the_storm_is_mapped_by_default():
    found = wanted()
    times = {valid for _, _, valid, _ in found}
    assert (min(times), max(times)) == (
        datetime(2026, 1, 25, tzinfo=timezone.utc), datetime(2026, 1, 27, 6, tzinfo=timezone.utc)
    )  # fmt: skip
    assert len(found) == len(set(found))
    # Every length has all three totals at each of its times.
    for fxx, count in ((6, 19), (12, 19), (24, 19), (48, 10)):
        for source in ("mrms", "hrrr", "gfs"):
            assert sum(item[:2] == ("accum", source) and item[3] == fxx for item in found) == count
    assert sum(item[:2] == ("ptype", "asos") for item in found) == 19


def test_a_longer_forecast_stands_in_for_the_type():
    found = wanted("--valid", "2026-01-25T21", "--fxx", "6", "48", "--product", "ptype")
    valid = VALID + timedelta(hours=3)
    # HRRR has no 48-hour forecast for this time, so there is no such map at all.
    assert found == [
        ("ptype", "hrrr", valid, 6), ("ptype", "gfs", valid, 9), ("ptype", "asos", valid, 0)
    ]  # fmt: skip


def test_download_carries_on_after_a_failure(tmp_path, requests_mock, capsys):
    requests_mock.get(MODELS["hrrr"].url.format(run=RUN, fxx=6) + ".idx", status_code=404)
    requests_mock.get(file_url(VALID, 6), status_code=404)
    url = MODELS["gfs"].rate_url.format(run=RUN, fxx=6)
    requests_mock.get(url + ".idx", text="1:0:d=x:PRATE:surface:0-6 hour ave fcst:")
    requests_mock.get(url, content=b"GRIB", status_code=206)
    requests_mock.get(MODELS["gfs"].url.format(run=RUN, fxx=6) + ".idx", status_code=404)
    requests_mock.get("https://noaa-goes19.s3.amazonaws.com/", status_code=404)

    assert run("download", tmp_path, "--fxx", "6", "--product", "accum") == 1
    assert [path.name for path in tmp_path.iterdir()] == ["gfs_rate_20260125_12z_f006.grib2"]
    assert capsys.readouterr().err.count("Skipped: 404") == 5


def test_stations_are_tried_for_every_time(tmp_path, monkeypatch, capsys):
    tried = []

    def download(valid, data):
        tried.append(valid)
        if valid == RUN:
            raise ValueError("no reports")
        return data

    monkeypatch.setattr(asos, "download", download)
    monkeypatch.setattr(cli, "downloads", lambda *args: [])
    options = ("--valid", "2026-01-25T18", "2026-01-25T12", "--product", "ptype")
    assert cli.main(["download", "--data", str(tmp_path), *options]) == 1
    assert tried == [RUN, VALID]
    assert "no reports" in capsys.readouterr().err


def test_plot_says_what_was_not_downloaded(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("wx_models.plot.download_borders", lambda: None)
    options = ("--fxx", "6", "--product", "accum")
    assert run("plot", tmp_path, "--output", str(tmp_path / "output"), *options) == 1
    errors = capsys.readouterr().err
    assert "gfs_rate_20260125_12z_f006.grib2 not found" in errors
    assert "mrms_accum_20260125_18z_06h.grib2 not found" in errors


def test_amounts_are_every_six_hours():
    args = cli.build_parser().parse_args(["plot"])
    windows = cli.amount_windows(args)
    assert len(windows) == 40
    runs = cli.runs(windows)
    assert runs[START := datetime(2026, 1, 25, tzinfo=timezone.utc)] == [6, 12, 24, 48]
    hours = cli.observed_hours(windows)
    assert (hours[0], len(hours)) == (START - timedelta(hours=47), 102)
