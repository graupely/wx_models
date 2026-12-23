from datetime import datetime, timedelta, timezone

import pytest

from wx_models import models
from wx_models.cli import build_parser, latest_valid, targets
from wx_models.models import MODELS, byte_range, download_accum, download_ptype, rate_blocks

RUN = datetime(2026, 2, 28, 18, tzinfo=timezone.utc)
INDEX = """1:0:d=2026022818:UGRD:10 m above ground:6 hour fcst:
1.1:0:d=2026022818:VGRD:10 m above ground:6 hour fcst:
2:4:d=2026022818:APCP:surface:0-6 hour acc fcst:
3:8:d=2026022818:APCP:surface:0-6 hour acc fcst:
4:12:d=2026022818:CSNOW:surface:6 hour fcst:
5:16:d=2026022818:CICEP:surface:6 hour fcst:
6:20:d=2026022818:CFRZR:surface:6 hour fcst:
7:24:d=2026022818:CRAIN:surface:6 hour fcst:
8:28:d=2026022818:CRAIN:surface:0-6 hour ave fcst:
9:32:d=2026022818:APCP:surface:0-1 day acc fcst:
"""


def serve(requests_mock, model, fxx, status_code=206):
    url = MODELS[model].url.format(run=RUN, fxx=fxx)
    requests_mock.get(url + ".idx", text=INDEX)
    requests_mock.get(url, content=b"GRIB", status_code=status_code)


def test_byte_range():
    assert byte_range(INDEX, "UGRD:10 m above ground:6 hour fcst") == "bytes=0-3"
    assert byte_range(INDEX, "APCP:surface:0-6 hour acc fcst") == "bytes=4-7"
    assert byte_range(INDEX, "APCP:surface:0-1 day acc fcst") == "bytes=32-"
    with pytest.raises(ValueError, match="not in the GRIB index"):
        byte_range(INDEX, "CRAIN:surface:16 hour fcst")


@pytest.mark.parametrize("model", MODELS)
def test_download_ptype_uses_instantaneous_flags_once(model, tmp_path, requests_mock):
    serve(requests_mock, model, 6)
    for _ in range(2):
        path = download_ptype(model, RUN + timedelta(hours=6), 6, tmp_path)
    assert path.read_bytes() == b"GRIB" * 4
    ranges = [r.headers["Range"] for r in requests_mock.request_history[1:]]
    assert ranges == ["bytes=24-27", "bytes=12-15", "bytes=20-23", "bytes=16-19"]


def test_download_accum_for_whole_days(tmp_path, requests_mock):
    serve(requests_mock, "hrrr", 24)
    download_accum("hrrr", RUN + timedelta(hours=24), 24, tmp_path)
    assert requests_mock.last_request.headers["Range"] == "bytes=32-"


@pytest.mark.parametrize(
    ("fxx", "expected"),
    [(1, [(0, 1)]), (6, [(0, 6)]), (9, [(0, 6), (6, 9)]), (18, [(0, 6), (6, 12), (12, 18)])],
)
def test_rate_blocks(fxx, expected):
    assert rate_blocks(fxx) == expected


def test_gfs_accum_downloads_and_adds_each_block(tmp_path, requests_mock, monkeypatch):
    for start, end in ((0, 6), (6, 9)):
        url = MODELS["gfs"].rate_url.format(run=RUN, fxx=end)
        requests_mock.get(url + ".idx", text=f"1:0:d=x:PRATE:surface:{start}-{end} hour ave fcst:")
        requests_mock.get(url, content=b"GRIB", status_code=206)
    valid = RUN + timedelta(hours=9)
    paths = download_accum("gfs", valid, 9, tmp_path)
    assert len(paths) == 2

    # 2 mm per hour for 6 hours, then 1 mm per hour for 3 hours.
    rates = dict(zip(paths, (2 / 3600, 1 / 3600), strict=True))
    monkeypatch.setattr(models, "_read", lambda path: (None, None, {"prate": rates[path]}))
    _, _, precip = models.read_accum("gfs", valid, 9, tmp_path)
    assert precip == pytest.approx(15 / 25.4)


def test_download_rejects_whole_file(tmp_path, requests_mock):
    serve(requests_mock, "hrrr", 6, status_code=200)
    with pytest.raises(RuntimeError, match="byte range"):
        download_accum("hrrr", RUN + timedelta(hours=6), 6, tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("model", "hour", "fxx", "expected"),
    [
        ("hrrr", 19, 18, True),
        ("hrrr", 19, 24, False),
        ("hrrr", 18, 48, True),
        ("hrrr", 18, 54, False),
        ("gfs", 18, 48, True),
        ("gfs", 19, 6, False),
        ("gfs", 19, 7, True),
        ("gfs", 18, 240, True),
        ("gfs", 19, 121, False),
    ],
)
def test_which_forecasts_exist(model, hour, fxx, expected):
    assert MODELS[model].has(RUN.replace(hour=hour), fxx) is expected


def test_latest_valid():
    assert latest_valid(RUN - timedelta(minutes=5)) == RUN - timedelta(hours=6)
    assert latest_valid(RUN + timedelta(minutes=5)) == RUN


def test_run_gives_a_valid_time_for_each_length():
    args = build_parser().parse_args(["plot", "--run", "2026-02-28T18", "--fxx", "1", "3"])
    assert targets(args) == [(RUN + timedelta(hours=1), 1), (RUN + timedelta(hours=3), 3)]
