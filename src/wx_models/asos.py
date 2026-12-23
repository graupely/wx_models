"""Read ASOS present weather from the Iowa Environmental Mesonet."""

from __future__ import annotations

import io
import time
from collections.abc import Iterable
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

from wx_models.categories import decode_metar
from wx_models.files import existing, save

IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
CONUS_STATES = [
    "AL", "AR", "AZ", "CA", "CO", "CT", "DE", "FL", "GA", "IA", "ID", "IL",
    "IN", "KS", "KY", "LA", "MA", "MD", "ME", "MI", "MN", "MO", "MS", "MT",
    "NC", "ND", "NE", "NH", "NJ", "NM", "NV", "NY", "OH", "OK", "OR", "PA",
    "RI", "SC", "SD", "TN", "TX", "UT", "VA", "VT", "WA", "WI", "WV", "WY",
]
WINDOW = timedelta(minutes=20)
COLUMNS = ["station", "valid", "lat", "lon", "types"]


def parse_reports(text: str) -> pd.DataFrame:
    """Parse an IEM CSV response, decoding the weather codes into sets of types."""
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    if not lines or not lines[0].startswith("station,"):
        raise ValueError(f"Unexpected ASOS response: {text[:200]!r}")
    table = pd.read_csv(io.StringIO("\n".join(lines)), dtype=str, keep_default_na=False)
    table["valid"] = pd.to_datetime(table["valid"], utc=True, errors="coerce")
    for column in ("lat", "lon"):
        table[column] = pd.to_numeric(table[column], errors="coerce")
    table["types"] = [decode_metar(codes) for codes in table["wxcodes"]]
    return table.dropna(subset=["valid", "lat", "lon"])[COLUMNS].reset_index(drop=True)


def _get(params: dict, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            response = requests.get(IEM_URL, params=params, timeout=90)
            response.raise_for_status()
            return response.text
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(3)
    raise ValueError("retries must be at least 1")


def _path(data: Path, valid: datetime) -> Path:
    return data / f"asos_{valid:%Y%m%d_%H}z.csv"


def download(valid: datetime, data: Path, states: Iterable[str] = CONUS_STATES) -> Path:
    """Save all reports near one valid time. A failed state raises an error."""
    path = _path(data, valid)
    if path.exists():
        return path
    lines = []
    for state in states:
        params = {
            "network": f"{state}_ASOS",
            "data": "wxcodes",
            "latlon": "yes",
            "format": "onlycomma",
            "tz": "UTC",
            "missing": "M",
        }
        for suffix, when in (("1", valid - WINDOW), ("2", valid + WINDOW)):
            params |= {
                f"year{suffix}": when.year,
                f"month{suffix}": when.month,
                f"day{suffix}": when.day,
                f"hour{suffix}": when.hour,
                f"minute{suffix}": when.minute,
            }
        text = _get(params)
        parse_reports(text)  # raises if the site sent an error page
        header, *rows = text.strip().splitlines()
        lines += rows if lines else [header, *rows]
    return save(path, ("\n".join(lines) + "\n").encode())


def available(valid: datetime, data: Path) -> bool:
    return _path(data, valid).exists()


def read(valid: datetime, data: Path) -> pd.DataFrame:
    """Return each station's report closest to the valid time."""
    return nearest_reports(parse_reports(existing(_path(data, valid)).read_text()), valid)


def nearest_reports(reports: pd.DataFrame, valid: datetime) -> pd.DataFrame:
    offset = (reports["valid"] - valid).abs()
    order = offset[offset <= WINDOW].sort_values(kind="stable").index
    return reports.loc[order].drop_duplicates("station").reset_index(drop=True)
