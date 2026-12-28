"""Fronts, highs and lows analyzed by NOAA's Weather Prediction Center (WPC)."""

from __future__ import annotations

import io
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from wx_models import web
from wx_models.files import existing, save

# Holds the last 7 days of bulletins.
LIST_URL = "https://api.weather.gov/products/types/COD"
PRODUCT_URL = "https://api.weather.gov/products/{id}"
HEADERS = {"User-Agent": "wx-models"}  # the service refuses requests without one
HIGH_RESOLUTION = "ASUS02"
INTERVAL = timedelta(hours=3)

_WRITTEN = re.compile(r"^(\d{3,4} [AP]M) E[SD]T \w{3} (\w{3} \d{1,2} \d{4})\s*$", re.MULTILINE)
# A high or low whose pressure was left out, such as "xxx 3091231".
_NO_PRESSURE = re.compile(rb"\bx+\s+\d+\b", re.IGNORECASE)


def analysis_time(valid: datetime) -> datetime:
    """Return the closest time with an analysis, which WPC makes every 3 hours."""
    midnight = valid.replace(hour=0, minute=0, second=0, microsecond=0)
    return midnight + round((valid - midnight) / INTERVAL) * INTERVAL


def _path(data: Path, valid: datetime) -> Path:
    return data / f"wpc_{analysis_time(valid):%Y%m%d_%H}z.txt"


def _written(bulletin: str) -> datetime:
    """Return when a bulletin was written, to tell a correction from the original."""
    match = _WRITTEN.search(bulletin)
    if not match:
        return datetime.min
    clock, day = match.groups()
    return datetime.strptime(f"{clock.zfill(7)} {day}", "%I%M %p %b %d %Y")


def _get(url: str) -> dict:
    response = web.get(url, headers=HEADERS, timeout=60)
    response.raise_for_status()
    return response.json()


def download(valid: datetime, data: Path) -> Path:
    """Save the latest version of the analysis closest to one valid time."""
    path = _path(data, valid)
    if path.exists():
        return path
    when = analysis_time(valid)
    bulletins = [
        _get(PRODUCT_URL.format(id=product["id"]))["productText"]
        for product in _get(LIST_URL)["@graph"]
        if product["wmoCollectiveId"] == HIGH_RESOLUTION
        and datetime.fromisoformat(product["issuanceTime"]) == when
    ]
    bulletins = [text for text in bulletins if f"VALID {when:%m%d%H}Z" in text]
    if not bulletins:
        raise ValueError(f"There is no WPC front analysis for {when:%Y-%m-%d %H} UTC")
    return save(path, max(bulletins, key=_written).encode())


def available(valid: datetime, data: Path) -> bool:
    return _path(data, valid).exists()


def read(valid: datetime, data: Path) -> pd.DataFrame:
    """Return a row for each front, trough, high and low.

    The columns are feature, strength (pressure in millibars) and geometry.
    """
    from metpy.io import parse_wpc_surface_bulletin

    text = _NO_PRESSURE.sub(b"", existing(_path(data, valid)).read_bytes())
    when = analysis_time(valid).astimezone(timezone.utc)
    return parse_wpc_surface_bulletin(io.BytesIO(text), year=when.year)
