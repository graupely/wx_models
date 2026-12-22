from datetime import datetime, timedelta, timezone

import pytest

from wx_models.hrrr import byte_range, download_accum, file_url

RUN = datetime(2026, 2, 28, 18, tzinfo=timezone.utc)
INDEX = """1:0:d=2026022818:CSNOW:surface:1 hour fcst:
2:4:d=2026022818:UGRD:10 m above ground:1 hour fcst:
2.1:4:d=2026022818:VGRD:10 m above ground:1 hour fcst:
3:8:d=2026022818:CRAIN:surface:1 hour fcst:
4:12:d=2026022818:APCP:surface:0-6 hour acc fcst:
5:16:d=2026022818:APCP:surface:5-6 hour acc fcst:
6:20:d=2026022818:APCP:surface:0-1 day acc fcst:
"""


def test_byte_range():
    assert byte_range(INDEX, ":CSNOW:surface:") == "bytes=0-3"
    assert byte_range(INDEX, ":UGRD:") == "bytes=4-7"
    assert byte_range(INDEX, "0-1 day acc") == "bytes=20-"


@pytest.mark.parametrize("pattern", [":CICEP:", ":APCP:"])
def test_byte_range_needs_one_match(pattern):
    with pytest.raises(ValueError, match="Expected one"):
        byte_range(INDEX, pattern)


@pytest.mark.parametrize(("fxx", "expected"), [(6, "bytes=12-15"), (24, "bytes=20-")])
def test_download_accum_once(fxx, expected, tmp_path, requests_mock):
    url = file_url(RUN, fxx)
    requests_mock.get(url + ".idx", text=INDEX)
    requests_mock.get(url, content=b"GRIB", status_code=206)
    for _ in range(2):
        path = download_accum(RUN + timedelta(hours=fxx), fxx, tmp_path / "data")
    assert path.read_bytes() == b"GRIB"
    assert requests_mock.call_count == 2
    assert requests_mock.last_request.headers["Range"] == expected


def test_download_rejects_whole_file(tmp_path, requests_mock):
    url = file_url(RUN, 6)
    requests_mock.get(url + ".idx", text=INDEX)
    requests_mock.get(url, content=b"everything", status_code=200)
    with pytest.raises(RuntimeError, match="byte range"):
        download_accum(RUN + timedelta(hours=6), 6, tmp_path)
    assert not list(tmp_path.iterdir())


def test_long_forecasts_need_a_main_run(tmp_path):
    with pytest.raises(ValueError, match="00, 06, 12 or 18"):
        download_accum(RUN + timedelta(hours=25), 24, tmp_path)
