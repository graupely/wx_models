from datetime import datetime, timezone

from wx_models import clock


def utc(*parts):
    return datetime(*parts, tzinfo=timezone.utc)


def test_label_gives_utc_and_mountain_time():
    assert clock.label(utc(2026, 1, 25, 12)) == "12Z Sun Jan 25 (5 AM MST)"
    assert clock.label(utc(2026, 1, 26, 0)) == "00Z Mon Jan 26 (5 PM MST)"
    assert clock.label(utc(2026, 1, 25, 12, 1), minutes=True) == "12:01Z"
