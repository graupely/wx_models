from datetime import datetime, timezone

import pytest

from wx_models.io.asos import IEM_URL, fetch, nearest_reports, parse_reports

VALID = datetime(2026, 2, 28, 19, tzinfo=timezone.utc)
CSV = """station,valid,lon,lat,wxcodes
BOU,2026-02-28 18:45,-105.0,40.0,-SN
BOU,2026-02-28 18:55,-105.0,40.0,M
DEN,2026-02-28 19:10,-104.6,39.8,-FZRAPL
OLD,2026-02-28 18:30,-104.0,39.0,RA
"""


def test_nearest_reports():
    stations = nearest_reports(parse_reports(CSV), VALID).set_index("station")
    assert set(stations.index) == {"BOU", "DEN"}
    # The closest report has no weather, so the earlier snow must not fill it in.
    assert stations.loc["BOU", "types"] == frozenset()
    assert stations.loc["DEN", "types"] == {"Freezing Rain", "Ice Pellets"}


def test_error_text_is_not_treated_as_no_data():
    with pytest.raises(ValueError, match="Unexpected ASOS response"):
        parse_reports("ERROR: try again")


def test_fetch_combines_states(requests_mock):
    requests_mock.get(IEM_URL, text=CSV)
    assert len(fetch(VALID, VALID, states=["CO", "WY"])) == 8
    assert requests_mock.request_history[0].qs["network"] == ["co_asos"]
