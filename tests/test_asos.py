from datetime import datetime, timezone

import pytest
import requests

from wx_models.asos import IEM_URL, download, parse_reports, read

VALID = datetime(2026, 2, 28, 19, tzinfo=timezone.utc)
CSV = """station,valid,lon,lat,wxcodes
BOU,2026-02-28 18:45,-105.0,40.0,-SN
BOU,2026-02-28 18:55,-105.0,40.0,M
DEN,2026-02-28 19:10,-104.6,39.8,-FZRAPL
OLD,2026-02-28 18:30,-104.0,39.0,RA
"""


def test_download_and_read(tmp_path, requests_mock):
    requests_mock.get(IEM_URL, text=CSV)
    path = download(VALID, tmp_path, states=["CO", "WY"])
    assert len(parse_reports(path.read_text())) == 8
    stations = read(VALID, tmp_path).set_index("station")
    assert set(stations.index) == {"BOU", "DEN"}
    # The closest report has no weather, so the earlier snow must not fill it in.
    assert stations.loc["BOU", "types"] == frozenset()
    assert stations.loc["DEN", "types"] == {"Freezing Rain", "Ice Pellets"}


def test_error_text_is_not_treated_as_no_data():
    with pytest.raises(ValueError, match="Unexpected ASOS response"):
        parse_reports("ERROR: try again")


def test_download_retries(tmp_path, requests_mock, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    requests_mock.get(IEM_URL, [{"status_code": 503}, {"text": CSV}])
    download(VALID, tmp_path, states=["CO"])
    assert requests_mock.call_count == 2

    requests_mock.get(IEM_URL, status_code=503)
    with pytest.raises(requests.HTTPError):
        download(VALID, tmp_path / "other", states=["CO"])
