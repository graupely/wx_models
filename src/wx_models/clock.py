"""Mountain time, which the maps are labelled in. Data files use UTC."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

MOUNTAIN = ZoneInfo("America/Denver")


def label(when: datetime, minutes: bool = False) -> str:
    """Write a time such as ``5 PM MST Tue Dec 22``, or ``5:01 PM`` with *minutes*."""
    local = when.astimezone(MOUNTAIN)
    clock = f"{local:%I:%M}" if minutes else f"{local:%I}"
    return f"{clock} {local:%p %Z %a %b} {local.day}".lstrip("0")


