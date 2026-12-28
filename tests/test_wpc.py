from datetime import datetime, timezone

import pytest

from wx_models import wpc

VALID = datetime(2026, 2, 28, 18, tzinfo=timezone.utc)
BULLETIN = """
000
ASUS02 KWBC 281800
CODSUS

CODED SURFACE FRONTAL POSITIONS
NWS WEATHER PREDICTION CENTER COLLEGE PARK MD
{written} EST SAT FEB 28 2026

VALID 022818Z
HIGHS 1030 4020705
LOWS {low} 3500995
COLD 3500995 3251000
3001010
TROF 4001100 3801080

$$
"""


def serve(requests_mock, *bulletins):
    """Serve bulletins as (id, WMO heading, issuance hour, text)."""
    products = []
    for name, heading, hour, text in bulletins:
        products.append(
            {
                "id": name,
                "wmoCollectiveId": heading,
                "issuanceTime": f"2026-02-28T{hour}:00:00+00:00",
            }
        )
        requests_mock.get(wpc.PRODUCT_URL.format(id=name), json={"productText": text})
    requests_mock.get(wpc.LIST_URL, json={"@graph": products})


@pytest.mark.parametrize(
    ("hour", "expected"), [(0, (28, 0)), (1, (28, 0)), (2, (28, 3)), (19, (28, 18)), (23, (1, 0))]
)
def test_analysis_time(hour, expected):
    when = wpc.analysis_time(VALID.replace(hour=hour))
    assert (when.day, when.hour) == expected


def test_download_uses_the_latest_correction(tmp_path, requests_mock):
    serve(
        requests_mock,
        ("a", "ASUS02", 18, BULLETIN.format(written="233 PM", low=990)),
        ("b", "ASUS02", 18, BULLETIN.format(written="1001 PM", low=993)),
        ("c", "ASUS02", 18, BULLETIN.format(written="916 PM", low=991)),
        ("d", "ASUS01", 18, "low resolution"),
        ("e", "ASUS02", 15, "earlier"),
    )
    wpc.download(VALID.replace(hour=19), tmp_path)
    analysis = wpc.read(VALID, tmp_path)
    assert analysis["feature"].tolist() == ["HIGH", "LOW", "COLD", "TROF"]
    assert analysis["strength"].tolist()[:2] == [1030, 993]
    assert list(analysis["geometry"][2].coords) == [(-99.5, 35), (-100, 32.5), (-101, 30)]

    count = requests_mock.call_count
    wpc.download(VALID, tmp_path)
    assert requests_mock.call_count == count


def test_no_analysis(tmp_path, requests_mock):
    serve(requests_mock, ("e", "ASUS02", 15, BULLETIN))
    with pytest.raises(ValueError, match="no WPC front analysis for 2026-02-28 18 UTC"):
        wpc.download(VALID, tmp_path)
    assert not wpc.available(VALID, tmp_path)


def test_read_leaves_out_a_center_without_pressure(tmp_path, requests_mock):
    text = BULLETIN.format(written="233 PM", low=990).replace("4020705", "4020705 xxx 3091231")
    serve(requests_mock, ("a", "ASUS02", 18, text))
    wpc.download(VALID, tmp_path)
    analysis = wpc.read(VALID, tmp_path)
    assert analysis["feature"].tolist() == ["HIGH", "LOW", "COLD", "TROF"]
