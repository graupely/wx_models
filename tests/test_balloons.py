import json
from datetime import datetime, timezone

import pytest

from wx_models import balloons

VALID = datetime(2026, 12, 24, 12, tzinfo=timezone.utc)
MANDATORY = """
USUS44 KOUN 241201 COR
MANOUN
72357 TTAA  74121 72357
99979 04141 30004 00179 ///// ///// 92796 04366 34021
85455 09956 31525 70930 18759 30541 50534 37525 27560
40686 41175 27546 30882 40384 26551
88455 42557 28055
31313 44108 81141=
"""
SIGNIFICANT = """
UMUS44 KOUN 241201 COR
SGLOUN
72357 TTBB  74128 72357
00979 04141 11969 03956 22967 03558 33966 ///// 44963
02562 55962 02562 66955 02963 77930 03966 88895 06563
99847 10156 11617 24758 22300 28133
21212 00979 30004 11960 32018
31313 44108 81141=
"""


def write(folder, *texts):
    reports = {str(i): [f"2026-12-24T12:0{i}", text] for i, text in enumerate(texts)}
    balloons._path(folder, VALID).write_text(json.dumps(reports))


def test_read_joins_mandatory_and_significant_levels(tmp_path):
    write(tmp_path, MANDATORY, SIGNIFICANT)
    levels = balloons.read(VALID, tmp_path)["72357"].set_index("pressure")
    assert list(levels.index) == [979, 969, 967, 963, 962, 955, 930, 925, 895, 850, 847, 700, 617, 500, 400]
    # An even last digit is above zero, an odd one below. Large spreads are whole degrees.
    assert levels.loc[979].tolist() == pytest.approx([-4.1, -8.2])
    assert levels.loc[895].tolist() == pytest.approx([-6.5, -19.5])
    assert levels.loc[925].tolist() == pytest.approx([-4.3, -20.3])


@pytest.mark.parametrize(
    ("group", "expected"),
    [("06960", (-6.9, -16.9)), ("15014", (15.0, 13.6)), ("00100", (-0.1, -0.1)), ("/////", None)],
)
def test_air(group, expected):
    found = balloons._air(group)
    assert found == (expected and pytest.approx(expected))


def test_corrections_win_and_short_reports_do_not(tmp_path):
    fixed = SIGNIFICANT.replace("00979 04141 11969", "00979 05041 11969")
    short = SIGNIFICANT.split("44963")[0] + "="
    write(tmp_path, SIGNIFICANT, fixed, short)
    levels = balloons.read(VALID, tmp_path)["72357"]
    assert levels["temp"][0] == 5.0


@pytest.mark.parametrize(
    "text",
    [
        SIGNIFICANT.replace("74128", "73128"),  # another day
        SIGNIFICANT.replace("74128", "74188"),  # a special launch at 18 UTC
        SIGNIFICANT.replace("72357", "70026"),  # Alaska
        "SGLOHX\n72327 TTBB  74118 72327 51515 10142=",  # no data
    ],
)
def test_other_reports_are_left_out(text, tmp_path):
    write(tmp_path, text)
    assert balloons.read(VALID, tmp_path) == {}


def serve(requests_mock, reports):
    """Let the service have some reports, by their minute after the hour."""
    listed = [{"id": f"r{minute}", "issuanceTime": f"2026-12-24T12:0{minute}"} for minute in reports]
    requests_mock.get(balloons.LIST_URL, [{"json": {"@graph": listed}}, {"json": {"@graph": []}}])
    for minute, text in reports.items():
        requests_mock.get(f"{balloons.LIST_URL}/r{minute}", json={"productText": text})


def test_the_last_correction_wins_in_any_order(tmp_path, requests_mock):
    fixed = SIGNIFICANT.replace("00979 04141 11969", "00979 05041 11969")
    serve(requests_mock, {1: fixed, 0: SIGNIFICANT})
    balloons.download(VALID, tmp_path)
    assert balloons.read(VALID, tmp_path)["72357"]["temp"][0] == 5.0


@pytest.mark.parametrize("hour", [12, 18])
def test_late_reports_are_added_to_those_saved(hour, tmp_path, requests_mock):
    valid = VALID.replace(hour=hour)
    first = SIGNIFICANT.replace("74128", f"74{hour}8")
    late = first.replace("72357", "72786")
    serve(requests_mock, {0: first})
    balloons.download(valid, tmp_path)
    assert list(balloons.read(valid, tmp_path)) == ["72357"]
    # The first is not listed any more, and is kept.
    serve(requests_mock, {1: late})
    balloons.download(valid, tmp_path)
    assert list(balloons.read(valid, tmp_path)) == ["72357", "72786"]
    count = requests_mock.call_count
    serve(requests_mock, {1: late})
    balloons.download(valid, tmp_path)
    assert requests_mock.call_count == count + 2  # only the two lists


def test_no_soundings_are_not_saved(tmp_path, requests_mock):
    requests_mock.get(balloons.LIST_URL, json={"@graph": []})
    with pytest.raises(ValueError, match="no balloon soundings"):
        balloons.download(VALID, tmp_path)
    assert not list(tmp_path.iterdir())


def test_a_time_without_extra_launches_is_fine(tmp_path, requests_mock):
    requests_mock.get(balloons.LIST_URL, json={"@graph": []})
    evening = VALID.replace(hour=18)
    balloons.download(evening, tmp_path)
    assert balloons.read(evening, tmp_path) == {}


def test_sites():
    sites = balloons.sites()
    assert sites.index.is_unique and sites["id"].is_unique
    assert sites["lat"].between(24, 50).all() and sites["lon"].between(-125, -66).all()
