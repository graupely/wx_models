from datetime import datetime, timedelta, timezone

import pytest

from wx_models import asos, cli, wpc
from wx_models.models import MODELS
from wx_models.mrms import file_url

VALID = datetime(2026, 2, 28, 18, tzinfo=timezone.utc)
RUN = VALID - timedelta(hours=6)


def run(command, tmp_path, *options):
    return cli.main([command, "--valid", "2026-02-28T18", "--data", str(tmp_path), *options])


def test_latest_valid():
    assert cli.latest_valid(VALID - timedelta(minutes=5)) == RUN
    assert cli.latest_valid(VALID + timedelta(minutes=5)) == VALID


def test_run_gives_a_valid_time_for_each_length():
    args = cli.build_parser().parse_args(["plot", "--run", "2026-02-28T12", "--fxx", "1", "3"])
    assert cli.targets(args) == [(RUN + timedelta(hours=1), 1), (RUN + timedelta(hours=3), 3)]


@pytest.mark.parametrize("hours", ["0", "-1", "1.5"])
def test_forecast_length_must_be_positive(hours, capsys):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["plot", f"--fxx={hours}"])
    assert "whole number above 0" in capsys.readouterr().err


def test_observations_are_not_expected_for_the_future():
    future = datetime.now(timezone.utc) + timedelta(days=1)
    args = cli.build_parser().parse_args(["plot", "--valid", f"{future:%Y-%m-%dT%H}"])
    assert cli.targets(args)
    assert cli.observed(args) == []


def test_download_carries_on_after_a_failure(tmp_path, requests_mock, capsys):
    requests_mock.get(MODELS["hrrr"].url.format(run=RUN, fxx=6) + ".idx", status_code=404)
    requests_mock.get(file_url(VALID, 6), status_code=404)
    url = MODELS["gfs"].rate_url.format(run=RUN, fxx=6)
    requests_mock.get(url + ".idx", text="1:0:d=x:PRATE:surface:0-6 hour ave fcst:")
    requests_mock.get(url, content=b"GRIB", status_code=206)
    requests_mock.get(MODELS["gfs"].url.format(run=RUN, fxx=6) + ".idx", status_code=404)
    requests_mock.get(wpc.LIST_URL, json={"@graph": []})
    requests_mock.get("https://noaa-goes19.s3.amazonaws.com/", status_code=404)

    assert run("download", tmp_path, "--fxx", "6", "--product", "accum") == 1
    assert [path.name for path in tmp_path.iterdir()] == ["gfs_rate_20260228_12z_f006.grib2"]
    errors = capsys.readouterr().err
    assert errors.count("Skipped: 404") == 5
    assert "will not show clouds" in errors


def test_missing_stations_and_fronts_are_not_failures(tmp_path, requests_mock, capsys):
    requests_mock.get(f"{asos.ARCHIVE_URL}/doc/ghcnh-station-list.csv", status_code=503)
    requests_mock.get(wpc.LIST_URL, status_code=503)
    for product in ("ptype", "weather"):
        (tmp_path / f"gfs_{product}_20260228_12z_f006.grib2").touch()
    options = ("--fxx", "6", "--product", "ptype", "--model", "gfs")
    assert run("download", tmp_path, *options) == 0
    errors = capsys.readouterr().err
    assert "will not show stations" in errors
    assert "will not show fronts" in errors


def test_stations_are_tried_for_every_time(tmp_path, monkeypatch, capsys):
    tried = []

    def download(valid, data):
        tried.append(valid)
        if valid == RUN:
            raise ValueError("no reports")
        return data

    monkeypatch.setattr(asos, "download", download)
    monkeypatch.setattr(wpc, "download", lambda valid, data: data)
    monkeypatch.setattr(cli.models, "download_ptype", lambda *args: tmp_path)
    monkeypatch.setattr(cli.models, "download_weather", lambda *args: tmp_path)
    options = ("--valid", "2026-02-28T12", "2026-02-28T18", "--fxx", "6", "--product", "ptype")
    assert cli.main(["download", "--data", str(tmp_path), *options]) == 0
    assert tried == [RUN, VALID]
    assert "Maps for 2026-02-28 12 UTC will not show stations" in capsys.readouterr().err


def test_plot_says_what_was_not_downloaded(tmp_path, capsys):
    options = ("--fxx", "6", "--product", "accum", "--model", "gfs")
    assert run("plot", tmp_path, "--output", str(tmp_path / "output"), *options) == 1
    errors = capsys.readouterr().err
    assert "gfs_rate_20260228_12z_f006.grib2 not found" in errors
    assert "mrms_accum_20260228_18z_06h.grib2 not found" in errors
