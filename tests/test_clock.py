from datetime import datetime, timedelta, timezone

from wx_models import clock


def utc(*parts):
    return datetime(*parts, tzinfo=timezone.utc)


def test_label_uses_mountain_time_and_date():
    assert clock.label(utc(2026, 12, 23, 0)) == "5 PM MST Tue Dec 22"
    assert clock.label(utc(2026, 7, 1, 18)) == "12 PM MDT Wed Jul 1"
    assert clock.label(utc(2026, 12, 23, 18), minutes=True) == "11:00 AM MST Wed Dec 23"


def test_map_times_follow_the_local_day():
    start = utc(2026, 12, 23, 20, 5)
    winter = clock.map_times(start, start + timedelta(hours=24))
    assert [time.hour for time in winter] == [22, 1, 4, 13, 16, 19]
    summer = clock.map_times(utc(2026, 7, 1, 12), utc(2026, 7, 1, 21))
    assert [time.hour for time in summer] == [12, 15, 18, 21]
