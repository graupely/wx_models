from datetime import datetime, timezone

from wx_models import clock


def utc(*parts):
    return datetime(*parts, tzinfo=timezone.utc)


def test_label_uses_mountain_time_and_date():
    assert clock.label(utc(2026, 12, 23, 0)) == "5 PM MST Tue Dec 22"
    assert clock.label(utc(2026, 7, 1, 18)) == "12 PM MDT Wed Jul 1"
    assert clock.label(utc(2026, 12, 23, 18), minutes=True) == "11:00 AM MST Wed Dec 23"


