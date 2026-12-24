"""Hourly forecasts and observations at one airport."""

from __future__ import annotations

import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import eccodes

from wx_models import models, web
from wx_models.files import save

INFO_URL = "https://aviationweather.gov/api/data/stationinfo"
METAR_URL = "https://aviationweather.gov/api/data/metar"
PAST_HOURS, AHEAD_HOURS = 24, 48
MPH_PER_KNOT = 1.15078
MPH_PER_MS = 2.23694
# HRRR winds follow its Lambert grid, which is turned from true north away from 97.5 W.
HRRR_CENTER, HRRR_TURN = -97.5, math.sin(math.radians(38.5))

_HOURLY_PRECIP = re.compile(r" P(\d{4})\b")
_GAUGE_OUT = re.compile(r" PNO\b")


def _get(url: str, **params) -> list[dict]:
    response = web.get(url, params={"format": "json", **params}, timeout=60)
    response.raise_for_status()
    return response.json() if response.content else []


def _row(when, temp_c, wind_mph, gust_mph, direction, precip) -> dict:
    """Return one time in Fahrenheit, miles per hour, degrees and inches."""
    return {
        "time": int(when.timestamp()),
        "temp": None if temp_c is None else round(temp_c * 1.8 + 32, 1),
        "wind": None if wind_mph is None else round(wind_mph, 1),
        "gust": None if gust_mph is None else round(gust_mph, 1),
        "dir": direction,
        "precip": None if precip is None else round(precip, 3),
    }


def observations(station: str) -> list[dict]:
    """Return the last day of reports, oldest first.

    Precipitation is only given in the last report of each hour, for that hour.
    """
    rows = []
    for entry in _get(METAR_URL, ids=station, hours=PAST_HOURS):
        when = datetime.fromtimestamp(entry["obsTime"], timezone.utc)
        precip = None
        remarks = entry["rawOb"].partition(" RMK")[2]
        # PNO means that the gauge is not working.
        if when.minute >= 50 and " AO2" in remarks and not _GAUGE_OUT.search(remarks):
            amount = _HOURLY_PRECIP.search(remarks)
            precip = int(amount[1]) / 100 if amount else 0
        wind, gust = entry.get("wspd"), entry.get("wgst")
        direction = entry.get("wdir")
        rows.append(
            _row(
                when,
                entry.get("temp"),
                None if wind is None else wind * MPH_PER_KNOT,
                None if gust is None else gust * MPH_PER_KNOT,
                direction if isinstance(direction, int) and wind else None,
                precip,
            )
        )
    return sorted(rows, key=lambda row: row["time"])


def values_at(path: Path, lat: float, lon: float, places: dict[str, int]) -> dict[str, float]:
    """Return each field in a GRIB file at the grid point nearest to a place.

    Finding the point is slow, so *places* remembers its number in each grid.
    """
    values = {}
    with open(path, "rb") as file:
        while (message := eccodes.codes_grib_new_from_file(file)) is not None:
            grid = eccodes.codes_get(message, "md5GridSection")
            if grid not in places:
                places[grid] = eccodes.codes_grib_find_nearest(message, lat, lon)[0].index
            name = eccodes.codes_get(message, "shortName")
            values[name] = eccodes.codes_get_double_element(message, "values", places[grid])
            eccodes.codes_release(message)
    return values


def forecast(
    model: str, run: datetime, first: int, last: int, lat: float, lon: float, data: Path
) -> list[dict]:
    """Return a run's forecasts from *first* to *last* hours at the point nearest to a place."""
    lengths = [
        fxx
        # Totals count from the start of the run, so each hour needs the one before it.
        for fxx in range(max(1, first - 1), last + 1)
        if models.MODELS[model].has(run + timedelta(hours=fxx), fxx)
    ]
    with ThreadPoolExecutor(8) as pool:
        paths = list(
            pool.map(
                lambda fxx: models.download_point(model, run + timedelta(hours=fxx), fxx, data),
                lengths,
            )
        )
    rows, before, places = [], 0, {}
    for fxx, path in zip(lengths, paths):
        values = values_at(path, lat, lon, places)
        u, v = values["10u"], values["10v"]
        toward = math.degrees(math.atan2(u, v))
        if model == "hrrr":
            toward += HRRR_TURN * (lon - HRRR_CENTER)
        total = values["tp"] / models.MM_PER_INCH
        rows.append(
            _row(
                run + timedelta(hours=fxx),
                values["2t"] - 273.15,
                math.hypot(u, v) * MPH_PER_MS,
                values["gust"] * MPH_PER_MS,
                round(toward + 180) % 360,
                max(0, total - before),
            )
        )
        before = total
    return [row for fxx, row in zip(lengths, rows) if fxx >= first]


def latest_runs(now: datetime) -> dict[str, list[datetime]]:
    """Return the runs to chart for each model, newest first.

    HRRR starts every hour, but only its 6-hourly runs reach two days ahead.
    """
    newest = models.latest_run("hrrr", models.MODELS["hrrr"].max_fxx, now, every=1)
    long = models.latest_run("hrrr", models.MODELS["hrrr"].long_max_fxx, now)
    gfs = models.latest_run("gfs", models.MODELS["gfs"].hourly_to, now)
    return {"hrrr": [newest, long] if newest > long else [long], "gfs": [gfs]}


def save_series(
    station: str, runs: dict[str, list[datetime]], now: datetime, data: Path, output: Path
) -> Path:
    """Save the last day of observations and two days of forecasts for the viewer to chart.

    Where a model's first run ends, its next run carries on.
    """
    found = _get(INFO_URL, ids=station)
    if not found:
        raise ValueError(f"The Aviation Weather Center does not know the station {station}")
    lat, lon = found[0]["lat"], found[0]["lon"]
    series = {"observed": observations(station)}
    for model, starts in runs.items():
        rows = series[model] = []
        for run in starts:
            first = (rows[-1]["time"] - int(run.timestamp())) // 3600 + 1 if rows else 1
            last = math.ceil((now - run) / timedelta(hours=1)) + AHEAD_HOURS
            if run != starts[-1]:
                # The rest of a run that another completes may not be there yet.
                last = min(last, models.MODELS[model].max_fxx)
            rows += forecast(model, run, first, last, lat, lon, data)
    content = {
        "station": station,
        "name": found[0]["site"],
        "now": int(now.timestamp()),
        "runs": {model: [int(run.timestamp()) for run in starts] for model, starts in runs.items()},
        "series": series,
    }
    return save(output / f"series_{station}.json", json.dumps(content).encode())
