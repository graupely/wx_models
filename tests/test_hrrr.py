from datetime import datetime, timezone

import pytest

from wx_models.io.hrrr import byte_range, download_fields, file_url

RUN = datetime(2026, 2, 28, 18, tzinfo=timezone.utc)
INDEX = """1:0:d=2026022818:CSNOW:surface:1 hour fcst:
2:4:d=2026022818:UGRD:10 m above ground:1 hour fcst:
2.1:4:d=2026022818:VGRD:10 m above ground:1 hour fcst:
3:8:d=2026022818:CRAIN:surface:1 hour fcst:
"""


def test_byte_range():
    assert byte_range(INDEX, ":CSNOW:surface:") == "bytes=0-3"
    assert byte_range(INDEX, ":UGRD:") == "bytes=4-7"
    assert byte_range(INDEX, ":CRAIN:surface:") == "bytes=8-"


@pytest.mark.parametrize("pattern", [":CICEP:", ":surface:"])
def test_byte_range_needs_one_match(pattern):
    with pytest.raises(ValueError, match="Expected one"):
        byte_range(INDEX, pattern)


def test_download_fields_then_reuse(tmp_path, requests_mock):
    url = file_url(RUN, 1)
    requests_mock.get(url + ".idx", text=INDEX)
    requests_mock.get(url, content=b"GRIB", status_code=206)
    path = tmp_path / "cache" / "x.grib2"
    for _ in range(2):
        download_fields(RUN, 1, [":CSNOW:", ":CRAIN:"], path)
    assert path.read_bytes() == b"GRIBGRIB"
    assert requests_mock.call_count == 3
    assert [r.headers.get("Range") for r in requests_mock.request_history[1:]] == [
        "bytes=0-3",
        "bytes=8-",
    ]


def test_download_rejects_whole_file(tmp_path, requests_mock):
    url = file_url(RUN, 1)
    requests_mock.get(url + ".idx", text=INDEX)
    requests_mock.get(url, content=b"everything", status_code=200)
    with pytest.raises(RuntimeError, match="byte range"):
        download_fields(RUN, 1, [":CSNOW:"], tmp_path / "x.grib2")
    assert not (tmp_path / "x.grib2").exists()
