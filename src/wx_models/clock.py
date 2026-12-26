"""Labels for times, in UTC and Mountain time."""

from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

MOUNTAIN = ZoneInfo("America/Denver")


def label(when: datetime, minutes: bool = False) -> str:
    """Write a time in UTC, such as ``12Z Sun Jan 25 (5 AM MST)`` or, with *minutes*, ``12:01Z``."""
    utc = when.astimezone(timezone.utc)
    if minutes:
        return f"{utc:%H:%M}Z"
    local = when.astimezone(MOUNTAIN)
    clock = f"{local:%I %p %Z}".lstrip("0")
    return f"{utc:%H}Z {utc:%a %b} {utc.day} ({clock})"


