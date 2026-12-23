"""Mountain time, which the maps are labelled in. Data files use UTC."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

MOUNTAIN = ZoneInfo("America/Denver")
# Forecast maps are for these hours, as they are looked at from 6 AM to 11 PM.
MAP_HOURS = (6, 9, 12, 15, 18, 21)


def label(when: datetime, minutes: bool = False) -> str:
    """Write a time such as ``5 PM MST Tue Dec 22``, or ``5:01 PM`` with *minutes*."""
    local = when.astimezone(MOUNTAIN)
    clock = f"{local:%I:%M}" if minutes else f"{local:%I}"
    return f"{clock} {local:%p %Z %a %b} {local.day}".lstrip("0")


def map_times(start: datetime, end: datetime) -> list[datetime]:
    """List the times from *start* to *end* to make forecast maps for, in UTC."""
    hour = start.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    times = []
    while hour <= end:
        if hour >= start and hour.astimezone(MOUNTAIN).hour in MAP_HOURS:
            times.append(hour)
        hour += timedelta(hours=1)
    return times
