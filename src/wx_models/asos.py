"""Read ASOS reports as original METAR text, from two NOAA sources.

The Aviation Weather Center has the last 30 days, up to the present. NOAA's hourly
archive (GHCNh) on AWS has older reports, but runs a few days behind.
"""

from __future__ import annotations

import csv
import io
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from wx_models import web
from wx_models.categories import decode_metar
from wx_models.files import existing, save

ARCHIVE_URL = "https://noaa-ghcnh-pds.s3.amazonaws.com/hourly"
RECENT_URL = "https://aviationweather.gov/api/data/metar"
# The Aviation Weather Center keeps 30 days. Leave a day to spare.
RECENT_DAYS = 29
# It returns at most 400 reports at once, and allows 100 requests a minute.
MAX_REPORTS = 400
STATIONS_PER_REQUEST = 100
SECONDS_PER_REQUEST = 0.7
RECENT_WORKERS = 4
CONUS_STATES = {
    "AL", "AR", "AZ", "CA", "CO", "CT", "DE", "FL", "GA", "IA", "ID", "IL",
    "IN", "KS", "KY", "LA", "MA", "MD", "ME", "MI", "MN", "MO", "MS", "MT",
    "NC", "ND", "NE", "NH", "NJ", "NM", "NV", "NY", "OH", "OK", "OR", "PA",
    "RI", "SC", "SD", "TN", "TX", "UT", "VA", "VT", "WA", "WI", "WV", "WY",
}
WINDOW = timedelta(minutes=20)
CHUNK = 64 * 1024
HEADER = ["station", "valid", "lat", "lon", "metar"]

_METAR = re.compile(r"\b[A-Z][A-Z0-9]{3} \d{6}Z .*")
# Remarks saying that the precipitation type or freezing rain sensor is not working.
_SENSOR_OUT = {"PWINO", "FZRANO"}


def parse_stations(text: str) -> list[dict[str, str]]:
    """Return the stations in the lower 48 states that send METARs."""
    return [
        row
        for row in csv.DictReader(io.StringIO(text))
        if row["ISO_CODE"] == "US" and row["ICAO"] and row["STATE"] in CONUS_STATES
    ]


def types_in_metar(metar: str) -> frozenset[str] | None:
    """Return the precipitation types in a METAR, or None if the station can't tell.

    Only stations marked AO2 have a sensor that tells rain from snow. Without one,
    a report with no weather does not mean that it was dry.
    """
    body, _, remarks = metar.partition(" RMK ")
    remarks = set(remarks.replace("$", " ").replace("=", " ").split())
    if "AO2" not in remarks or remarks & _SENSOR_OUT:
        return None
    return decode_metar(body)


def file_url(station: str, year: int) -> str:
    return f"{ARCHIVE_URL}/access/by-year/{year}/psv/GHCNh_{station}_{year}.psv"


def _time(line: bytes) -> datetime:
    return datetime.fromisoformat(line.split(b"|", 3)[2].decode()).replace(tzinfo=timezone.utc)


def _read_chunk(session: requests.Session, url: str, first: int) -> tuple[list[bytes], int, int]:
    """Return the whole rows in one chunk, where the next chunk starts, and the file size."""
    headers = {"Range": f"bytes={first}-{first + CHUNK - 1}"}
    response = session.get(url, headers=headers, timeout=60)
    response.raise_for_status()
    size = int(response.headers["Content-Range"].rpartition("/")[2])
    # The first line is the header or was cut. The last is empty or was cut.
    _, *rows, cut = response.content.split(b"\n")
    # Start at the newline before the cut line, so that the next chunk has all of it.
    return rows, first + len(response.content) - len(cut) - 1, size


def rows_between(
    session: requests.Session, url: str, start: datetime, end: datetime
) -> tuple[list[bytes], bool]:
    """Return a yearly file's rows in a time range, and whether it goes on after *end*.

    A file can be 50 MB, and its rows are in time order, so this searches for the
    right place instead of downloading all of it.
    """
    low = 0
    _, _, high = _read_chunk(session, url, low)
    while high - low > CHUNK:
        middle = (low + high) // 2
        rows, _, _ = _read_chunk(session, url, middle)
        if rows and _time(rows[0]) < start:
            low = middle
        else:
            high = middle

    found = []
    while True:
        rows, following, size = _read_chunk(session, url, low)
        for row in rows:
            if _time(row) > end:
                return found, True
            if _time(row) >= start:
                found.append(row)
        if low + CHUNK >= size:
            return found, False
        low = following


def _report(station: dict[str, str], when: datetime, text: str) -> list[tuple]:
    """Return one row to save, or nothing if the text holds no METAR."""
    match = _METAR.search(text)
    if not match:
        return []
    position = station["LATITUDE"], station["LONGITUDE"]
    return [(station["ICAO"], when.isoformat(), *position, match[0].strip())]


def parse_row(station: dict[str, str], row: bytes) -> list[tuple]:
    """Return one row to save from a row of the archive, or nothing if it holds no METAR."""
    return _report(station, _time(row), row.decode(errors="replace").replace("|", "\n"))


def _recent_entries(session: requests.Session, ids: list[str], valid: datetime) -> list[dict]:
    """Return every report from some stations in the hour around one time."""
    params = {
        "ids": ",".join(ids),
        "format": "json",
        "hours": 1,
        "date": f"{valid + WINDOW:%Y%m%d_%H%M}",
    }
    started = time.monotonic()
    response = session.get(RECENT_URL, params=params, timeout=60)
    response.raise_for_status()
    time.sleep(max(0, RECENT_WORKERS * SECONDS_PER_REQUEST - (time.monotonic() - started)))
    entries = response.json() if response.content else []
    if len(entries) >= MAX_REPORTS and len(ids) > 1:
        # Some were probably left out, so ask again in two halves.
        half = len(ids) // 2
        return _recent_entries(session, ids[:half], valid) + _recent_entries(
            session, ids[half:], valid
        )
    return entries


def recent_reports(
    session: requests.Session, stations: list[dict[str, str]], valid: datetime
) -> list[tuple]:
    """Return METARs near one time from the Aviation Weather Center."""
    by_id = {station["ICAO"]: station for station in stations}
    ids = list(by_id)
    batches = [
        ids[i : i + STATIONS_PER_REQUEST] for i in range(0, len(ids), STATIONS_PER_REQUEST)
    ]
    with ThreadPoolExecutor(RECENT_WORKERS) as pool:
        results = pool.map(lambda batch: _recent_entries(session, batch, valid), batches)
        entries = [entry for result in results for entry in result]
    reports = []
    for entry in entries:
        when = datetime.fromtimestamp(entry["obsTime"], timezone.utc)
        if abs(when - valid) <= WINDOW:
            reports += _report(by_id[entry["icaoId"]], when, entry["rawOb"])
    return reports


def _station_reports(
    session: requests.Session, station: dict[str, str], valid: datetime
) -> list[tuple] | None:
    """Return a station's METARs near one time, or None if its file stops too early."""
    start, end = valid - WINDOW, valid + WINDOW
    rows = []
    for year in range(start.year, end.year + 1):  # two files around midnight on 1 January
        url = file_url(station["GHCN_ID"], year)
        try:
            found, goes_on = rows_between(session, url, start, end)
        except requests.HTTPError as error:
            if error.response.status_code == 404:  # no reports that year
                continue
            raise
        if year == end.year and not goes_on:
            return None
        rows += found
    return [
        report
        for row in rows
        for report in parse_row(station, row)
    ]


def archive_reports(
    session: requests.Session, stations: list[dict[str, str]], valid: datetime
) -> list[tuple]:
    """Return METARs near one time from NOAA's hourly archive."""
    with ThreadPoolExecutor(web.WORKERS) as pool:
        results = list(pool.map(lambda station: _station_reports(session, station, valid), stations))
    # A few files stop early because the station closed. Most do when the time is too recent.
    if results.count(None) > len(results) / 2:
        raise ValueError(f"NOAA's ASOS archive does not reach {valid:%Y-%m-%d %H} UTC yet")
    return [report for result in results if result for report in result]


def _path(data: Path, valid: datetime) -> Path:
    return data / f"asos_{valid:%Y%m%d_%H}z.csv"


def download(valid: datetime, data: Path) -> Path:
    """Save the METARs near one valid time."""
    path = _path(data, valid)
    if path.exists():
        return path
    age = datetime.now(timezone.utc) - valid
    fetch = recent_reports if age < timedelta(days=RECENT_DAYS) else archive_reports
    with web.session(tries=6) as session:
        response = session.get(f"{ARCHIVE_URL}/doc/ghcnh-station-list.csv", timeout=60)
        response.raise_for_status()
        reports = fetch(session, parse_stations(response.text), valid)
    if not reports:
        raise ValueError(f"There are no ASOS reports for {valid:%Y-%m-%d %H} UTC")
    text = io.StringIO()
    csv.writer(text).writerows([HEADER, *sorted(reports)])
    return save(path, text.getvalue().encode())


def available(valid: datetime, data: Path) -> bool:
    return _path(data, valid).exists()


def read(valid: datetime, data: Path) -> pd.DataFrame:
    """Return the report closest to the valid time from each station that can tell types."""
    reports = pd.read_csv(existing(_path(data, valid)), dtype={"station": str, "metar": str})
    reports["valid"] = pd.to_datetime(reports["valid"], utc=True)
    reports["types"] = [types_in_metar(metar) for metar in reports["metar"]]
    order = (reports["valid"] - valid).abs().sort_values(kind="stable").index
    nearest = reports.loc[order].drop_duplicates("station")
    return nearest[nearest["types"].notna()].reset_index(drop=True)
